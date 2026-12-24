"""A small, static-shape NVDEC test. Only our own 256x256 x265 8-bit fixture is supported.

Uses tinygrad's parser, NVK interface, and synchronous queue submission. The
method sequence follows nv_encdec in tinygrad/runtime/ops_nv.py (MIT). Keeping
the frame position concrete avoids a JIT variable binding failure on this build.
"""
import argparse, os, time, json, hashlib
from pathlib import Path
os.environ["DEV"] = "NVK+NV:PTX"
import numpy as np
from tinygrad import Device
from tinygrad.runtime.ops_nv import nvm, nv_gpu, nv_flags, NVKIface
from extra.hevc.hevc import parse_hevc_file_headers

W=H=256
LUMA=W*H
N=LUMA*3//2

def index_map():
    # NVIDIA block-linear layout: 2 x 64x8 GOBs stacked vertically per block.
    y,x=np.indices((H*3//2,W))
    return (((y//16)*(W//64)+x//64)*1024+(y//8%2)*512+(x%16)+(y%4)*16
            +(x//16%2)*64+(y//4%2)*128+(x//32%2)*256).ravel()

class Direct:
    def __init__(self, stream):
        self.data=stream
        desc, self.frames, w,h,lw,lh,co=parse_hevc_file_headers(stream,device="PYTHON")
        assert (w,h,lw,lh,co)==(W,H,W,H,LUMA) and 2<=len(self.frames)<=16
        assert max(f[2] for f in self.frames)<4 and max(f[1] for f in self.frames)<(1<<19)
        self.control=bytes(desc.data())
        assert len(self.control)==768*len(self.frames)
        self.dev=d=Device["NV"]
        assert isinstance(d.iface,NVKIface) and d.iface.viddec_class==nv_gpu.NVC9B0_VIDEO_DECODER
        assert "ENCDEC:0" in d.fifos
        self.allocated=[]
        def new(size):
            s=d.iface.alloc(size,cpu_access=True)
            assert s.buf%256==0 and s.buf < (1<<40) and s.host is not None
            self.allocated.append(s)
            s.host[:size]=bytes(size)
            return s
        self.inp=new(1<<20)
        self.desc=new(4096)
        self.coloc=new(2<<20)
        self.filt=new(2<<20)
        self.stat=new(4096)
        self.surfaces=[new(N) for _ in range(4)]
        self.idx=index_map()
        assert np.array_equal(np.sort(self.idx),np.arange(N))

    def send(self, frame):
        start,n,slot,_,_=self.frames[frame]
        self.inp.host[:n+256]=self.data[start:start+n]+bytes(256)
        self.desc.host[:768]=self.control[frame*768:(frame+1)*768]
        self.stat.host[:4096]=bytes(4096)
        g=nv_gpu
        words=nvm(4,g.NVC9B0_SET_APPLICATION_ID,g.NVC9B0_SET_APPLICATION_ID_ID_HEVC)
        flags=nv_flags("NVC9B0_SET_CONTROL_PARAMS",codec_type="hevc",testrun_env="prod_run",
                       gptimer_on=1,err_conceal_on=1,mbtimer_on=1,event_trace_logging_on=1)
        words+=nvm(4,g.NVC9B0_SET_CONTROL_PARAMS,flags)
        words+=nvm(4,g.NVC9B0_SET_DRV_PIC_SETUP_OFFSET,self.desc.buf>>8,self.inp.buf>>8)
        for pos,buf in enumerate(self.surfaces):
            words+=nvm(4,g.NVC9B0_SET_PICTURE_LUMA_OFFSET0+4*pos,buf.buf>>8)
            words+=nvm(4,g.NVC9B0_SET_PICTURE_CHROMA_OFFSET0+4*pos,(buf.buf+LUMA)>>8)
        words+=nvm(4,g.NVC9B0_SET_COLOC_DATA_OFFSET,self.coloc.buf>>8)
        words+=nvm(4,g.NVC9B0_SET_NVDEC_STATUS_OFFSET,self.stat.buf>>8)
        words+=nvm(4,g.NVC9B0_HEVC_SET_TILE_SIZES_OFFSET,(self.desc.buf>>8)+2,self.filt.buf>>8)
        words+=nvm(4,g.NVC9B0_SET_INTRA_TOP_BUF_OFFSET,(self.filt.buf+H*(608+4864+152+2000))>>8)
        words+=nvm(4,g.NVC9B0_EXECUTE,0)
        self.dev._submit_cmds("ENCDEC:0",*words)
        return np.frombuffer(bytes(self.surfaces[slot].host[:N]),np.uint8)[self.idx]

    def close(self):
        for s in self.allocated: self.dev.iface.free(s)

def arithmetic():
    """Check signed, clipped HEVC weighted prediction on new luma inputs."""
    from hevc_templates import PROGRAMS, affine
    rng = np.random.default_rng(559)
    for name, params in PROGRAMS.items():
        d = Direct(Path(name+"-256.hevc").read_bytes())
        try:
            assert len(d.frames) == 2 and [r[2] for r in d.frames] == [0, 1]
            key, inter = d.send(0), d.send(1)
            assert np.array_equal(inter[:LUMA], affine(key[:LUMA], *params))
            tests = [np.tile(np.arange(256, dtype=np.uint8), 256), np.zeros(LUMA, np.uint8),
                     np.full(LUMA, 255, np.uint8)]
            tests.extend(rng.integers(0, 256, (9, LUMA), dtype=np.uint8))
            errors = 0
            physical = np.empty(N, dtype=np.uint8)
            physical[d.idx[LUMA:]] = 128
            for x in tests:
                physical[d.idx[:LUMA]] = x
                d.surfaces[0].host[:N] = physical.tobytes()
                actual = d.send(1)
                errors += int(np.count_nonzero(actual[:LUMA] != affine(x, *params)))
            print(json.dumps(dict(codec="hevc", engine="ENCDEC:0", program=name,
                                  weight=params[0], denominator=1<<params[1], offset=params[2],
                                  slice_bytes=d.frames[1][1], inputs=len(tests), pixels=len(tests)*LUMA,
                                  errors=errors)), flush=True)
            if errors:
                raise ArithmeticError("HEVC weighted prediction differs from the integer formula")
        finally:
            d.close()


def verify():
    d=Direct(Path("test.hevc").read_bytes())
    expected=np.fromfile("test.nv12",np.uint8).reshape(-1,N)
    assert len(expected)==len(d.frames)
    for i,src in enumerate(expected):
        t=time.monotonic()
        actual=d.send(i)
        elapsed=time.monotonic()-t
        diff=abs(src.astype(int)-actual)
        print(json.dumps(dict(frame=i,interface=type(d.dev.iface).__name__,engine="ENCDEC:0",
                         codec="hevc",bytes=N,different=int(np.count_nonzero(diff)),max_error=int(diff.max()),
                         sha256=hashlib.sha256(actual).hexdigest(),submission_and_read_ms=round(elapsed*1e3,3))),flush=True)
        assert np.array_equal(src,actual)
    d.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arithmetic",action="store_true")
    arithmetic() if p.parse_args().arithmetic else verify()
