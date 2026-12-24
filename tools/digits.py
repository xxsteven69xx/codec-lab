"""Two quantized dense layers. Every data-dependent dot product can run on H.264 ME.

Training: straight-through quantization, dropout, Adam and integer translations.
The final 5,000 examples in the training set are kept for model selection.
"""
import argparse, gzip, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
from codec import Motion, local

HASHES={
    "train-images-idx3-ubyte.gz":"440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz":"3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz":"8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz":"f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
def load(test=False):
    name="t10k" if test else "train"
    n=10000 if test else 60000
    def read(suffix,offset):
        f=f"{name}-{suffix}.gz"
        data=local(f).read_bytes()
        if hashlib.sha256(data).hexdigest()!=HASHES[f]: raise IOError("Wrong MNIST checksum: "+f)
        return np.frombuffer(gzip.decompress(data),np.uint8,offset=offset)
    return read("images-idx3-ubyte",16).reshape(n,28,28),read("labels-idx1-ubyte",8).reshape(n)

def augment(images,rng):
    n=len(images)
    y,x=np.indices((28,28),dtype=np.float32)
    ty,tx=rng.choice([-2,-1,0,1,2],p=[.04,.18,.56,.18,.04],size=(2,n,1,1))
    shear=rng.uniform(-.15,.15,size=(n,1,1)).astype(np.float32)
    iy=(y+ty).clip(0,27).astype(np.int32)
    ix=(x+tx+np.rint(shear*(y-14))).clip(0,27).astype(np.int32)
    return images[np.arange(n)[:,None,None],iy,ix]

def inputs(images,small=False):
    if small:
        x=images.reshape(-1,14,2,14,2).sum((2,4),dtype=np.uint16)
        x=np.pad(x,((0,0),(1,1),(1,1)))>=4*100
    else:
        # Three 256-way dots cover every pixel of the central 24x28 crop
        # and 96 of the 112 border pixels; only the four 2x2 corners are omitted.
        x=(images.reshape(-1,784)[:,KEEP]>=100)
    return x.reshape(len(images),-1).astype(np.float32)

Y,X=np.indices((28,28))
KEEP=np.flatnonzero(~(((Y<2)|(Y>=26))&((X<2)|(X>=26))))

class Adam:
    def __init__(self,params):
        self.params=params
        self.m=[np.zeros_like(p) for p in params]
        self.v=[np.zeros_like(p) for p in params]
        self.step=0

    def update(self,grads,lr):
        self.step+=1
        scale=lr*math.sqrt(1-.999**self.step)/(1-.9**self.step)
        for p,g,m,v in zip(self.params,grads,self.m,self.v):
            m*=.9; m+=.1*g
            v*=.999; v+=.001*g*g
            p-=scale*m/(np.sqrt(v)+1e-8)

def quant(w,s,q=4):
    return np.rint(w/s).clip(-q,q).astype(np.int8)

def loss_grad(z,y):
    z=z-z.max(axis=1,keepdims=True)
    p=np.exp(z)
    p/=p.sum(axis=1,keepdims=True)
    idx=np.arange(len(y)),y
    loss=-np.log(np.maximum(p[idx],1e-30)).mean()
    p[idx]-=1
    return float(loss),p/len(y)

def padded(w):
    assert w.shape[1]<=256
    return np.pad(w,((0,0),(0,256-w.shape[1])))

class Dense:
    """A y = x @ W.T engine for unsigned 1–4 bit x, signed integer W.

    For bit b, use s=2*b-1. b@W.T = (s@W.T + rowsum(W))/2.
    Row sums are static bias corrections, independent of the input.
    """
    def __init__(self,batch,nout,q=4):
        self.batch=batch
        self.me=Motion(batch,np.zeros((nout,256),np.int8),q)
        self.loaded=None
        self.dots=0
    def __call__(self,x,w,bits=1):
        assert w.shape[1]==x.shape[1] and w.dtype==np.int8 and 1<=bits<=8
        assert x.min()>=0 and x.max()<(1<<bits)
        total=np.zeros((len(x),len(w)),np.int32)
        for j in range(0,w.shape[1],256):
            a=padded(x[:,j:j+256].astype(np.int8))
            piece=padded(w[:,j:j+256])
            if self.loaded is None or not np.array_equal(piece,self.loaded):
                self.me.set_weights(piece)
                self.loaded=piece
                self.offset=piece.sum(axis=1,dtype=np.int32)
            for bit in range(bits):
                signs=(((a>>bit)&1)*2-1).astype(np.int8)
                total+=((self.me.dot(signs)+self.offset)//2)<<bit
                self.dots+=len(a)*len(w)
        return total.astype(np.float32)
    def close(self): self.me.close()

class Digits:
    def __init__(self,dim=768,hidden=192,seed=2026):
        rng=np.random.default_rng(seed)
        self.w1=(rng.standard_normal((hidden,dim))*(.11 if dim==768 else .18)).astype(np.float32)
        self.w2=(rng.standard_normal((10,hidden))*.09).astype(np.float32)
        self.b1=np.zeros(hidden,np.float32)
        self.b2=np.zeros(10,np.float32)
        self.s1=.055 if dim==768 else .095
        self.s2=.072
        self.hs=.57
        self.hevc=False
        self.engines=[]
        self.params=[self.w1,self.b1,self.w2,self.b2]
        self.opt=Adam(self.params)
        self.refresh()

    def refresh(self):
        self.q1=quant(self.w1,self.s1)
        self.q2=quant(self.w2,self.s2)
    def hardware(self,batch):
        try:
            self.engines.append(Dense(batch,len(self.w1)))
            self.engines.append(Dense(batch,10))
        except Exception:
            self.close()
            raise
    def forward(self,x,rng=None):
        v=self.engines[0](x,self.q1) if self.engines else x@self.q1.astype(np.float32).T
        a=v*self.s1+self.b1
        h=((3*v+16)//32).clip(0,15) if self.hevc else np.rint(a/self.hs).clip(0,15)
        keep=.8 if rng is not None else 1
        mask=(rng.random(h.shape,dtype=np.float32)<keep) if rng is not None else 1
        h*=mask
        out=self.engines[1](h,self.q2,4) if self.engines else h@self.q2.astype(np.float32).T
        return out*(self.hs/keep*self.s2)+self.b2,(v,a,h,mask,keep,out)

    def update(self,x,y,rng,lr):
        logits,(v,a,h,mask,keep,out)=self.forward(x,rng)
        loss,dz=loss_grad(logits,y)
        dh=(dz@self.q2.astype(np.float32))*(self.s2/keep)*mask*(a>0)*(a<15*self.hs)
        self.opt.update([dh.T@x,dh.sum(0),(dz.T@h)*(self.hs/keep),dz.sum(0)],lr)
        np.clip(self.w1,-4*self.s1,4*self.s1,out=self.w1)
        np.clip(self.w2,-4*self.s2,4*self.s2,out=self.w2)
        self.refresh()
        return loss

    def save(self,path):
        np.savez_compressed(path,q1=self.q1,b1=self.b1,q2=self.q2,b2=self.b2,s1=self.s1,s2=self.s2,hs=self.hs)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            m=cls(f["q1"].shape[1],f["q1"].shape[0])
            m.s1,m.s2,m.hs=map(float,[f["s1"],f["s2"],f["hs"]])
            m.hevc=bool(f["hevc"]) if "hevc" in f else False
            if m.hevc and (m.s1!=3*m.hs/32 or np.any(f["b1"])):
                raise ValueError("Weights do not match the 3/32 HEVC activation")
            m.w1[:]=f["q1"]*m.s1; m.w2[:]=f["q2"]*m.s2
            m.b1[:]=f["b1"]; m.b2[:]=f["b2"]
            m.refresh()
            return m
    def close(self):
        for e in self.engines: e.close()
        self.engines=[]

def log(**obj):
    print(json.dumps(obj),flush=True)

def train(args):
    imgs,y=load()
    rng=np.random.default_rng(args.seed)
    model=Digits.load(args.start) if args.start else Digits(256 if args.small else 768,args.hidden,args.seed)
    def prep(images): return inputs(images,model.w1.shape[1]==256)
    if args.hardware: model.hardware(args.batch)
    val=prep(imgs[55000:])
    best=-1
    for epoch in range(args.epochs):
        t=time.monotonic()
        loss=[]
        lr=args.lr*(.12+.88*(1+math.cos(math.pi*epoch/args.epochs))/2)
        order=rng.permutation(55000)[:args.count]
        for start in range(0,len(order),args.batch):
            ind=order[start:start+args.batch]
            images=augment(imgs[ind],rng) if not args.no_aug else imgs[ind]
            loss.append(model.update(prep(images),y[ind],rng,lr))
        pred=model.forward(val)[0].argmax(1)
        acc=float(np.mean(pred==y[55000:]))
        if acc>best:
            model.save(args.out)
            best=acc
        log(epoch=epoch+1,train=len(order),lr=lr,loss=float(np.mean(loss)),validation=acc,best=best,
            seconds=round(time.monotonic()-t,3),backend="nvenc" if args.hardware else "numpy",
            nvenc_dots=sum(x.dots for x in model.engines))
    model.close()

def evaluate(args):
    imgs,y=load(args.test)
    if not args.test: imgs,y=imgs[55000:],y[55000:]
    m=Digits.load(args.start)
    x=inputs(imgs,m.w1.shape[1]==256)
    t=time.monotonic()
    reference,(v,_,_,_,_,out)=m.forward(x)
    cpu=time.monotonic()-t
    if args.hardware: m.hardware(args.batch)
    t=time.monotonic()
    logits,(a,_,_,_,_,b)=m.forward(x)
    elapsed=time.monotonic()-t
    pred=logits.argmax(1)
    assert np.array_equal(v,a) and np.array_equal(out,b) and np.array_equal(logits,reference)
    log(split="test" if args.test else "validation",samples=len(x),correct=int((pred==y).sum()),
        accuracy=float((pred==y).mean()),exact_integer_outputs=int(v.size+out.size),
        backend="nvenc" if args.hardware else "numpy",numpy_ms=cpu*1e3,elapsed_ms=elapsed*1e3,
        nvenc_dots=sum(x.dots for x in m.engines),layers=[x.me.counters() for x in m.engines])
    m.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cmd",choices=["train","eval"])
    p.add_argument("--seed",type=int,default=1729)
    p.add_argument("--start")
    p.add_argument("--out",default="digits.npz")
    p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--hidden",type=int,default=192)
    p.add_argument("--lr",type=float,default=.005)
    p.add_argument("--count",type=int,default=55000)
    p.add_argument("--no-aug",action="store_true")
    p.add_argument("--hardware",action="store_true")
    p.add_argument("--test",action="store_true")
    p.add_argument("--small",action="store_true")
    args=p.parse_args()
    if args.cmd=="train": train(args)
    else: evaluate(args)
