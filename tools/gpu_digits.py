"""NVDEC -> CUDA -> NVENC -> CUDA -> NVENC. Only input, reports and checkpoints leave VRAM."""
import argparse, json, os, time
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from codec import local
from resident import Matrix,Av1,Filter
from digits import Digits, KEEP, load, log

def cuda(a): return torch.as_tensor(a,device="cuda")

class Engine:
    def __init__(self,model,stack,hardware=True,threshold=100,*,parallel=False):
        self.hardware=hardware
        if not 1 <= threshold <= 255:
            raise ValueError("Threshold must be a positive byte")
        self.threshold=threshold
        self.keep=cuda(KEEP)
        self.s1,self.s2,self.hs=model.s1,model.s2,model.hs
        self.w1,self.b1,self.w2,self.b2=map(cuda,model.params)
        self.filter=None
        self.hevc=model.hevc
        self.activation=None
        self.layers=[]
        self.streams=[]
        if hardware:
            if parallel:
                self.streams=[torch.cuda.Stream() for _ in range(2)]
                for stream in self.streams:
                    with torch.cuda.stream(stream):
                        self.layers.append(stack.enter_context(Matrix(192,128,1,groups=3,stream=stream)))
            else:
                for i in range(3): self.layers.append(stack.enter_context(Matrix(64,256,1)))
            self.layers.append(stack.enter_context(Matrix(64,10,4)))
            if self.hevc:
                self.activation=stack.enter_context(Filter(local("hidden-256.hevc")))
        self.refresh()
    def refresh(self):
        self.q1=(self.w1/self.s1).round().clamp(-4,4).to(torch.int8)
        self.q2=(self.w2/self.s2).round().clamp(-4,4).to(torch.int8)
        if self.streams:
            self.parts=[w.view(128,3,256).transpose(0,1).reshape(384,256) for w in self.q1.chunk(2)]
        else:
            self.parts=[u.contiguous() for u in self.q1.split(256,dim=1)]
    def paired(self,x):
        # Each independent encoder handles 128 output neurons. All three
        # parts of the dot are vertically stacked in the same NV12 picture.
        current=torch.cuda.current_stream()
        u=x.reshape(64,3,256).transpose(0,1).reshape(192,256)
        outputs=[]
        try:
            for i,s in enumerate(self.streams):
                s.wait_stream(current)
                with torch.cuda.stream(s):
                    outputs.append(self.layers[i](u,self.parts[i]))
        finally:
            for s in self.streams: current.wait_stream(s)
            for a in outputs: a.record_stream(current)
        return torch.cat(outputs,1).view(3,64,256).sum(0,dtype=torch.int32)
    def costs(self,row):
        """Read the actual encoder result for one example from each input tile."""
        if not 0<=row<64 or not self.hardware:
            raise ValueError("Need a hardware example index in 0..63")
        if not self.streams:
            return torch.stack([m.costs(row+1)[row] for m in self.layers[:3]],dim=1)
        current=torch.cuda.current_stream()
        halves=[]
        for s,m in zip(self.streams,self.layers[:2],strict=True):
            with torch.cuda.stream(s):
                data=m.costs(192).view(3,64,128)[:,row,:]
            current.wait_stream(s)
            data.record_stream(current)
            halves.append(data)
        return torch.cat(halves,1).T.contiguous()
    def filtered(self,x):
        if self.filter is not None:
            assert len(x)==64
            tiles=F.pad(x,(2,2,2,2)).view(8,8,32,32).permute(0,2,1,3).reshape(256,256)
            frame=self.filter(tiles)
            x=frame.view(8,32,8,32).permute(0,2,1,3).reshape(64,32,32)[:,2:-2,2:-2]
        return x
    def features(self,x):
        return (x.reshape(len(x),784)[:,self.keep]>=self.threshold).to(torch.uint8)
    def preprocess(self,x):
        return self.features(self.filtered(x))
    def forward(self,x,training=False,reference=False):
        hw=self.hardware and not reference
        if hw and self.streams:
            z=self.paired(x)
        elif hw:
            z=sum(self.layers[i](u.contiguous(),self.parts[i]) for i,u in enumerate(x.split(256,dim=1)))
        else: z=x.float()@self.q1.float().T
        raw=z.float()*self.s1+self.b1
        if hw and self.hevc:
            # Weighted prediction is pointwise, so padding the unused rows
            # has no effect on this 64-image inference batch.
            packed=F.pad((z+96).clamp(0,255).byte(),(0,0,0,256-len(z)))
            h=self.activation(packed)[:len(z)].float()
        elif self.hevc:
            h=((3*z+16)//32).clamp(0,15).float()
        else:
            h=(raw/self.hs).round().clamp(0,15)
        if hw and self.hevc:
            self.last_hidden=h
        if training:
            mask=torch.rand_like(h)>.1
            h=h*mask
        s=self.layers[-1](h.to(torch.uint8),self.q2) if hw else h@self.q2.float().T
        logits=s.float()*(self.hs*self.s2/(.9 if training else 1))+self.b2
        if training: return logits,(raw,mask,h)
        return logits,z,s
    def check(self):
        for op in self.layers: op.check()
    def save(self,path):
        np.savez_compressed(path,q1=self.q1.cpu().numpy(),q2=self.q2.cpu().numpy(),
            b1=self.b1.cpu().numpy(),b2=self.b2.cpu().numpy(),s1=self.s1,s2=self.s2,hs=self.hs)

def dirty(x,seed=8191,amount=1.):
    g=torch.Generator(device="cuda").manual_seed(seed)
    y=x.float()+torch.randn(x.shape,generator=g,device="cuda")*(54*amount)
    # A small percentage of dead/hot pixels in addition to Gaussian noise.
    u=torch.rand(x.shape,generator=g,device="cuda")
    return torch.where(u<.035*amount,255.,torch.where(u>1-.035*amount,0.,y)).clamp(0,255).round().byte()

def batches(xs):
    for i in range(0,len(xs),64):
        x=xs[i:i+64]
        if len(x)<64: x=torch.cat([x,x[:1].expand(64-len(x),-1,-1)])
        yield x

@torch.no_grad()
def evaluate(net,images,y,tag,verify=True):
    n=len(y)
    # Compare both matrix stages after the timed pass. The test harness can
    # retain the preprocessed inputs and outputs without copying to the host.
    xs=[]; outputs=[]; h1=[]; h2=[]; gate=[]
    net.forward(net.preprocess(images[:64]))
    torch.cuda.synchronize()
    t=time.perf_counter()
    for raw in batches(images):
        x=net.preprocess(raw)
        logits,z,s=net.forward(x)
        if verify:
            xs.append(x); h1.append(z); h2.append(s)
            if net.hevc: gate.append(net.last_hidden)
        outputs.append(logits)
    scores=torch.cat(outputs)[:n]
    pred=scores.argmax(1)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    net.check()
    if verify:
        gold,a,b=net.forward(torch.cat(xs)[:n],reference=True)
        assert torch.equal(a,torch.cat(h1)[:n]) and torch.equal(b,torch.cat(h2)[:n])
        assert torch.equal(scores,gold)
        if net.hevc:
            assert torch.equal(torch.cat(gate)[:n], ((3*a+16)//32).clamp(0,15))
    accuracy=(pred==y).sum().item()
    log(run=tag,n=n,correct=accuracy,accuracy=accuracy/n,verified_outputs=n*266 if verify else 0,
        verified_hevc=n*256 if verify and net.hevc else 0,
        ms=elapsed*1000,images_sec=n/elapsed,loss=F.cross_entropy(scores,y).item())
    return accuracy

@torch.no_grad()
def finetune(net,images,y,valid,labels,args):
    # The straight-through backward pass and Adam run in CUDA. Quantized
    # matrix products in *both* forward layers go through NVENC.
    params=[net.w1,net.b1,net.w2,net.b2]
    opt=torch.optim.Adam(params,lr=args.lr,fused=True)
    best=-1
    for ep in range(args.epochs):
        t=time.monotonic()
        opt.param_groups[0]["lr"]=args.lr/(ep+1)
        perm=torch.randperm(len(y),device="cuda")
        losses=[]
        for step,idx in enumerate(perm[:len(y)//64*64].view(-1,64)):
            img=images[idx]
            if step%2==0: img=dirty(img,1663+step+ep*1301)
            x=net.preprocess(img)
            z,(pre,mask,h)=net.forward(x,training=True)
            yy=y[idx]
            losses.append(F.cross_entropy(z,yy))
            dz=z.softmax(1)
            dz.scatter_add_(1,yy[:,None],-torch.ones_like(dz[:,:1]))
            dz/=64
            dh=(dz@net.q2.float())*(net.s2/.9)*mask*(pre>0)*(pre<15*net.hs)
            grads=(dh.T@x.float(),dh.sum(0),dz.T@h*(net.hs/.9),dz.sum(0))
            for p,g in zip(params,grads): p.grad=g
            opt.step()
            net.w1.clamp_(-4*net.s1,4*net.s1)
            net.w2.clamp_(-4*net.s2,4*net.s2)
            net.refresh()
        net.check()
        log(epoch=ep+1,training_loss=torch.stack(losses).mean().item(),seconds=time.monotonic()-t,
            nvenc_dots=sum(m.dots for m in net.layers),updates=len(losses))
        score=evaluate(net,valid,labels,"valid-clean")+evaluate(net,dirty(valid),labels,"valid-noisy")
        if score>best:
            best=score
            net.save(args.out)

def main(args):
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    imgs,y=load(args.test)
    imgs=cuda(imgs.copy()); y=cuda(y.copy()).long()
    valid,labels=(imgs,y) if args.test else (imgs[55000:],y[55000:])
    model=Digits.load(local(args.model))
    with ExitStack() as stack:
        net=Engine(model,stack,threshold=args.threshold,parallel=args.parallel)
        noisy=dirty(valid)
        if args.epochs:
            assert not args.test
            if net.hevc:
                raise ValueError("Use train_video_digits.py --hevc for the HEVC activation")
            net.filter=stack.enter_context(Av1(local(args.filters[0]+"-256-8.ivf")))
            finetune(net,imgs[:55000],y[:55000],valid,labels,args)
        else:
            for name in args.filters:
                with ExitStack() as ctx:
                    net.filter=None if name=="none" else ctx.enter_context(Av1(local(name+"-256-8.ivf")))
                    evaluate(net,valid,labels,name+"-clean")
                    evaluate(net,noisy,labels,name+"-noisy")
            log(engine_calls=[e.calls for e in net.layers],nvenc_dots=sum(m.dots for m in net.layers),
                held_out="test" if args.test else "validation",model=args.model,threshold=net.threshold,
                parallel=args.parallel)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="mnist.npz")
    p.add_argument("--threshold",type=int,default=100)
    p.add_argument("--epochs",type=int,default=0)
    p.add_argument("--out",default="work/robust.npz")
    p.add_argument("--lr",type=float,default=.0006)
    p.add_argument("--test",action="store_true")
    p.add_argument("--parallel",action="store_true",help="Split the hidden layer across two NVENC streams")
    p.add_argument("--filters",nargs="+",default=["blur","none"])
    main(p.parse_args())
