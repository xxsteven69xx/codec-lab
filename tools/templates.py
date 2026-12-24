"""Produce a reusable AV1 P picture with signalled, symmetric Wiener taps."""
import argparse, os, struct, subprocess, sys
from pathlib import Path
import numpy as np

FILTERS={
    "identity":(0,0,0,0,0,0),
    "blur":(0,8,32,0,8,32),
    "sharpen":(-2,-4,-8,-2,-4,-8),
    "horizontal":(3,-7,15,0,0,0),
    "vertical":(0,0,0,3,-7,15),
}
ARITHMETIC={
    "quarter":(0,0,32,0,0,0),   # [1,2,1]/4
    "inertia":(0,0,8,0,0,0),    # [1,14,1]/16
}

def write_template(enc,path,wh,taps,bits=8):
    # Identical textured frames encourage zero-MV inter copy with no residual.
    rng=np.random.default_rng(861)
    y=rng.integers(16,236,(wh,wh),np.uint16)
    frame=np.concatenate((y.ravel(),np.full(wh*wh//2,128,np.uint16)))
    frame=(frame << (bits-8)).astype("u1" if bits==8 else "<u2").tobytes()
    options=["--good","-y","--ivf","--width="+str(wh),"--height="+str(wh),"--i420","--threads=1",
             "--limit=2","--passes=1","--lag-in-frames=0","--cpu-used=3","--end-usage=q","--cq-level=14",
             "--min-q=14","--max-q=14","--enable-restoration=1","--loopfilter-control=0","--enable-cdef=0",
             "--enable-tpl-model=0","--deltaq-mode=0","--enable-keyframe-filtering=0","--enable-ref-frame-mvs=0",
             "--enable-global-motion=0","--cdf-update-mode=0","--disable-kf",
             "--bit-depth="+str(bits),"--input-bit-depth="+str(bits),"-o",str(path),"-"]
    def encode(second):
        p=subprocess.run([enc,*options],env={**os.environ,"CODEC_LAB_TAPS":",".join(map(str,taps))},
                         input=frame+second,capture_output=True)
        if p.returncode!=0 or b"CODEC_LAB inter" not in p.stderr: raise RuntimeError(p.stderr.decode()[-1000:])
    encode(frame)
    # Use the actual reconstructed key as the target to force a zero residual.
    # Even a one-level residual between identical source frames breaks reuse.
    encode(decode_yuv(path,bits)[:len(frame)])
    data=path.read_bytes()
    first=struct.unpack_from("<I",data,32)[0]
    second=struct.unpack_from("<I",data,44+first)[0]
    assert len(data)==56+first+second
    print(path.name,wh,bits,first,second,taps,flush=True)
    return data

def wiener(x,taps,bits=8):
    # AV1 7.17.4: horizontal round/clip then vertical round and output clip.
    # Assumes 8/10-bit. For stripe boundaries the standard substitutes a
    # replicated second line at +/-3; inputs in the demo leave a guard band.
    def accum(a,t,axis):
        k=[*t,128-2*sum(t),*reversed(t)]
        s=np.pad(a,((0,0),(3,3)) if axis==1 else ((3,3),(0,0)),mode="edge")
        return sum(v*(s[:,i:i+a.shape[1]] if axis==1 else s[i:i+a.shape[0],:]) for i,v in enumerate(k))
    y=(accum(x.astype(np.int32),taps[:3],1)+4)>>3
    y=y.clip(-(1<<(bits+3)),(1<<(bits+5))-(1<<(bits+3))-1)
    # At a 64-pixel stripe boundary the third outer line is replaced with
    # the second one. The templates disable CDEF and deblocking.
    z=accum(y,taps[3:],0)
    for row in range(56,len(y),64):
        if row+2<len(y):
            z[row-1]+=taps[3]*(y[row+1]-y[row+2])
            z[row]+=taps[3]*(y[row-2]-y[row-3])
    return ((z+1024)>>11).clip(0,(1<<bits)-1).astype(x.dtype)

def decode_yuv(path,bits):
    fmt="yuv420p" if bits==8 else "yuv420p10le"
    return subprocess.check_output(["ffmpeg","-v","error","-c:v","libdav1d","-i",str(path),
                                  "-pix_fmt",fmt,"-f","rawvideo","-"])

def cpu(path,bits):
    data=decode_yuv(path,bits)
    wh=struct.unpack_from("<H",path.read_bytes(),12)[0]
    return np.frombuffer(data,"u1" if bits==8 else "<u2").reshape(2,wh*3//2,wh)[:,:wh]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--enc",default="build/aom-build/aomenc")
    p.add_argument("--wh",type=int,default=256)
    p.add_argument("--bits",type=int,default=8)
    p.add_argument("--out",type=Path,default=Path("fixtures"))
    p.add_argument("--arithmetic",action="store_true")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for name,taps in (ARITHMETIC if a.arithmetic else FILTERS).items():
        path=a.out/f"{name}-{a.wh}-{a.bits}.ivf"
        write_template(a.enc,path,a.wh,taps,a.bits)
        key,inter=cpu(path,a.bits)
        if name=="identity": assert np.array_equal(key,inter)
        d=inter.astype(int)-wiener(key,taps,a.bits)
        print("inter changes from key:",np.count_nonzero(inter!=key),"errors vs analytic filter:",np.count_nonzero(d),abs(d).max())
        assert not np.any(d)
