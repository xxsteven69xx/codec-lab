"""PyTorch CUDA tensor interface to the hardware engines; no CPU data fallback."""
import ctypes as ct, json, time
from pathlib import Path
from functools import lru_cache
import torch
from codec import local

@lru_cache
def library():
    lib=ct.CDLL(str(local("libresident.so")))
    p,i,s=ct.c_void_p,ct.c_int,ct.c_char_p
    for key,r,args in [
        ("gpu_error",s,[]),("gpu_new",p,[i,i,i,i,s]),("gpu_run",i,[p,p,p,p,p,i]),("gpu_free",None,[p]),
        ("gpu_pair",i,[p,p,p,p,p,p,p,p,i,i,i]),
        ("gpu_records",i,[p,p,i]),("gpu_attach",i,[p,p]),("gpu_grouped",p,[i,i,i,i,s,i]),
        ("filter_new",p,[s]),("filter_run",i,[p,p,p]),("filter_tile",i,[p,s,i]),("filter_free",None,[p])]:
        fn=getattr(lib,key)
        fn.argtypes=args
        fn.restype=r
    return lib

def ensure(ok):
    if not ok: raise RuntimeError(library().gpu_error().decode())

def default_stream():
    if torch.cuda.current_stream().cuda_stream!=0 or torch.cuda.current_device()!=0:
        raise RuntimeError("This operator requires device 0 and its default CUDA stream")

class Matrix:
    """Unsigned activation, signed weight, int32 result. 256 coefficients per tile."""
    def __init__(self,b,k,bits,q=4,*,stream=None,groups=1):
        self.stream=torch.cuda.default_stream(0) if stream is None else stream
        self.check_stream()
        self.errors=torch.zeros(1,dtype=torch.int32,device="cuda")
        self.b,self.k,self.bits,self.q=b,k,bits,q
        if type(groups) is not int or not 1<=groups<=b or b%groups:
            raise ValueError("Groups must divide the batch")
        self.groups=groups
        args=(b,k,bits,q,bytes(local("layout.ptx")))
        self.obj=library().gpu_new(*args) if groups==1 else library().gpu_grouped(*args,groups)
        ensure(self.obj)
        if self.stream.cuda_stream:
            try:
                ensure(library().gpu_attach(self.obj,self.stream.cuda_stream)==0)
            except Exception:
                self.close()
                raise
        self.last=None
        self.calls=self.dots=self.writes=0
    def check_stream(self):
        if torch.cuda.current_device()!=0 or torch.cuda.current_stream()!=self.stream:
            raise RuntimeError("Use the same CUDA:0 stream as the matrix session")
    def __call__(self,x,w):
        self.check_stream()
        if not (self.obj and x.is_cuda and w.is_cuda and x.device.index==w.device.index==0 and
                x.dtype==torch.uint8 and w.dtype==torch.int8 and x.shape==(self.b,256) and
                w.shape==(self.k*self.groups,256) and x.is_contiguous() and w.is_contiguous()):
            raise ValueError("Expected contiguous CUDA:0 uint8 activations and int8 weights of the configured shape")
        version=None if w.is_inference() else w._version
        refresh=(self.last is not w or version is None or self.version!=version)
        y=torch.empty((self.b,self.k),device="cuda",dtype=torch.int32)
        ensure(library().gpu_run(self.obj,x.data_ptr(),w.data_ptr(),y.data_ptr(),self.errors.data_ptr(),int(refresh))==0)
        self.last=w
        self.version=version
        self.calls+=1
        self.writes+=int(refresh)
        self.dots+=self.b*self.k*self.bits
        return y
    def costs(self,rows=1):
        """Actual mbCost for the first rows of the last submission, on CUDA."""
        self.check_stream()
        if not self.obj or not self.calls or not 1<=rows<=self.b*self.bits:
            raise ValueError("No such rows in this operator")
        records=torch.empty((rows,self.k,6),dtype=torch.int32,device="cuda")
        ensure(library().gpu_records(self.obj,records.data_ptr(),rows)==0)
        return records[:,:,5].contiguous()
    def check(self):
        self.stream.synchronize()
        n=int(self.errors.item())
        if n: raise ArithmeticError(f"NVENC flagged {n} invalid inputs or unreliable dot products")
    def close(self):
        if self.obj:
            torch.cuda.synchronize()
            library().gpu_free(self.obj)
            self.obj=None
    def __enter__(self): return self
    def __exit__(self,*args):
        try:
            if args[0] is None: self.check()
        finally: self.close()

def paired(ops,x,weights):
    """Submit prepared, contiguous tiles using two independent digit streams."""
    a,b=ops
    w0,w1=weights
    if not (a.obj and b.obj and a.stream!=b.stream and a.stream.cuda_stream and
            b.stream.cuda_stream and (a.b,a.k,a.groups,a.bits,a.q)==(b.b,b.k,b.groups,b.bits,b.q)):
        raise ValueError("Use two matching matrices on dedicated streams")
    if (not all(t.is_cuda and t.device.index==0 and t.is_contiguous() for t in (x,w0,w1)) or
            torch.cuda.current_device()!=0 or x.ndim!=4 or x.shape[2:]!=(a.b,256) or
            x.dtype!=torch.uint8 or w0.dtype!=torch.int8 or w1.dtype!=torch.int8 or
            w0.ndim!=3 or w1.shape!=w0.shape or w0.shape[1:]!=(a.k*a.groups,256)):
        raise ValueError("Invalid CUDA tiles for paired NVENC")
    inputs,chunks=x.shape[:2]
    sets=len(w0)
    if not (0<inputs<=sets<=4096 and sets%inputs==0 and 0<chunks<=2048):
        raise ValueError("Invalid paired tile counts")
    y=torch.empty((2,sets*chunks*a.b,a.k),dtype=torch.int32,device="cuda")
    current=torch.cuda.current_stream()
    for m in ops:
        m.stream.wait_stream(current)
        m.last=None
    try:
        ensure(library().gpu_pair(a.obj,b.obj,x.data_ptr(),w0.data_ptr(),w1.data_ptr(),
                                  y.data_ptr(),a.errors.data_ptr(),b.errors.data_ptr(),sets,inputs,chunks)==0)
    finally:
        for m in ops: current.wait_stream(m.stream)
    for m in ops:
        m.calls+=sets*chunks
        m.writes+=sets
        m.dots+=sets*chunks*m.b*m.k*m.bits
    return y.unbind()

class Filter:
    """One GPU-resident operation per submission: AV1 restoration or HEVC weighted prediction."""
    def __init__(self,path):
        default_stream()
        torch.cuda.init()
        self.obj=library().filter_new(bytes(Path(path)))
        ensure(self.obj)
        self.programmable=Path(path).name=="identity-256-8.ivf"
    def configure(self,*kernels):
        """Change Wiener taps in an initialized decoder, without a parser call."""
        from av1_tile import tile
        default_stream()
        if not self.obj or not self.programmable:
            raise ValueError("Use the identity-256-8.ivf template to load AV1 kernels")
        data=tile(*kernels)
        ensure(library().filter_tile(self.obj,data,len(data))==0)
        return data
    def __call__(self,x):
        default_stream()
        if not (self.obj and x.dtype==torch.uint8 and x.is_cuda and x.device.index==0 and
                x.shape==(256,256) and x.is_contiguous()):
            raise ValueError("Expected one contiguous 256x256 CUDA:0 uint8 frame")
        y=torch.empty_like(x)
        ensure(library().filter_run(self.obj,x.data_ptr(),y.data_ptr())==0)
        return y
    def close(self):
        if self.obj:
            library().filter_free(self.obj)
            self.obj=None
    def __enter__(self): return self
    def __exit__(self,*args): self.close()

# Preserve the explicit name used by earlier, AV1-specific experiments.
Av1 = Filter

def main():
    torch.manual_seed(1729)
    torch.set_float32_matmul_precision("highest")
    with Av1(local("identity-256-8.ivf")) as op:
        x=torch.randint(256,(256,256),dtype=torch.uint8,device="cuda")
        y=op(x)
        assert torch.equal(x,y)
        print(json.dumps(dict(op="av1",pixels=x.numel(),errors=0)),flush=True)
    for b,k,bits in [(64,256,1),(64,10,4),(32,128,4),(1,49,4),(32,256,4)]:
        with Matrix(b,k,bits) as op:
            t=time.monotonic()
            errors=torch.zeros(1,dtype=torch.int64,device="cuda")
            for step in range(28):
                if step%4==0: w=torch.randint(-4,5,(k,256),device="cuda",dtype=torch.int8)
                x=torch.randint(0,1<<bits,(b,256),device="cuda",dtype=torch.uint8)
                y=op(x,w)
                z=x.float()@w.float().T
                errors+=torch.count_nonzero(y!=z)
            n=errors.item()
            print(json.dumps(dict(op="matrix",shape=[b,k],bits=bits,errors=n,flagged=op.errors.item(),
                                  outputs=b*k*28,dots=op.dots,weights=op.writes,seconds=time.monotonic()-t)),flush=True)
            assert n==0
if __name__=="__main__": main()
