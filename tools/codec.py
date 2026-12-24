"""Small ctypes interface to the fixed-function matrix layer."""
import ctypes as ct
import os
from pathlib import Path
import numpy as np

def local(name):
    root=Path(__file__).resolve().parents[1]
    for parent in [Path(__file__).resolve().parent,root/"build",root/"models",root/"fixtures",Path.cwd()]:
        p=parent/name
        if p.is_file(): return p
    raise FileNotFoundError(name)

class Motion:
    def __init__(self,batch,weights,q=3,anchor=None,preset=1):
        self.b, self.k, self.q = batch, len(weights), q
        anchor=127-16*q if anchor is None else anchor
        self.lib=l=ct.CDLL(str(local("libmotion.so")))
        ptr=ct.c_void_p
        l.motion_create.argtypes=[ct.c_int]*5
        l.motion_create.restype=ptr
        l.motion_error.restype=ct.c_char_p
        l.motion_weights.argtypes=[ptr,ptr]
        l.motion_score.argtypes=[ptr]*4
        l.motion_times.argtypes=[ptr,ptr]
        l.motion_times.restype=None
        l.motion_close.argtypes=[ptr]
        l.motion_close.restype=None
        self.obj=l.motion_create(self.b,self.k,q,anchor,preset)
        if not self.obj: raise RuntimeError(l.motion_error().decode())
        try: self.set_weights(weights)
        except Exception:
            self.close()
            raise

    def set_weights(self,w):
        assert self.obj and w.shape==(self.k,256) and w.dtype==np.int8
        w=np.ascontiguousarray(w)
        if self.lib.motion_weights(self.obj,w.ctypes.data):
            raise RuntimeError(self.lib.motion_error().decode())

    def raw(self,x):
        assert self.obj and x.shape==(self.b,256) and x.dtype==np.int8
        x=np.ascontiguousarray(x)
        values=np.empty((self.b,self.k),np.int32)
        flags=np.empty_like(values,dtype=np.uint8)
        if self.lib.motion_score(self.obj,x.ctypes.data,values.ctypes.data,flags.ctypes.data):
            raise RuntimeError(self.lib.motion_error().decode())
        return values,flags

    def distances(self,x):
        assert x.ndim==2 and x.shape[1]==256 and x.dtype==np.int8
        out=np.empty((len(x),self.k),np.int32)
        for start in range(0,len(x),self.b):
            chunk=x[start:start+self.b]
            n=len(chunk)
            if n<self.b: chunk=np.pad(chunk,((0,self.b-n),(0,0)),mode="edge")
            v,f=self.raw(chunk)
            if f[:n].any():
                raise ArithmeticError(f"{np.count_nonzero(f[:n])} unreliable NVENC results; adjust anchor/quantization")
            out[start:start+n]=v[:n]//8
        return out

    def dot(self,signs):
        if signs.dtype!=np.int8 or np.any(np.abs(signs)!=1):
            raise ValueError("Expected binary {-1,+1} int8 activations")
        return 256*self.q-self.distances(signs*self.q)

    def counters(self):
        arr=np.empty(3,np.float64)
        self.lib.motion_times(self.obj,arr.ctypes.data)
        return dict(upload_ms=arr[0]/1e3,nvenc_submit_wait_ms=arr[1]/1e3,calls=int(arr[2]))

    def close(self):
        if self.obj: self.lib.motion_close(self.obj)
        self.obj=None

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
