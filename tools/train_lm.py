"""A small GPT-like causal transformer with four-bit activation quantization.

The torch graph is the training surrogate. Exported integer projections are
executed independently using the H.264 matrix operator in language.py.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from corpus import VOCAB

D=128
HEADS=4
DEPTH=4
WINDOW=96
Q=4
V=len(VOCAB)

def snap(w,s,lo,hi):
    return torch.round(w/s).clamp(lo,hi)

def wscale(w):
    return (w.detach().abs().mean(dim=1,keepdim=True)*(3.1/Q)).clamp_min(1e-7)

class Linear(nn.Linear):
    def __init__(self,inp,out,positive=False):
        super().__init__(inp,out,bias=False)
        self.quant=False
        self.positive=positive
    def forward(self,x):
        w=self.weight
        if self.quant:
            # Scales are per output row (weights) and per token (activation).
            sx=(x.detach().abs().amax(-1,keepdim=True)/(15 if self.positive else 7)).clamp_min(1e-7)
            sw=wscale(w)
            x=x+(snap(x,sx,0 if self.positive else -7,15 if self.positive else 7)*sx-x).detach()
            w=w+(snap(w,sw,-Q,Q)*sw-w).detach()
        return F.linear(x,w)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qk=Linear(D,2*D)
        self.v=Linear(D,D)
        self.out=Linear(D,D)
        self.up=Linear(D,2*D)
        self.down=Linear(2*D,D,positive=True)
    def forward(self,x):
        b,t,d=x.shape
        nx=F.rms_norm(x,(D,),eps=1e-5)
        q,k=self.qk(nx).chunk(2,dim=-1)
        v=self.v(nx)
        q,k,v=(a.reshape(b,t,HEADS,d//HEADS).transpose(1,2) for a in (q,k,v))
        att=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(att.transpose(1,2).contiguous().reshape(b,t,d))
        return x+self.down(F.relu(self.up(F.rms_norm(x,(D,),eps=1e-5))))

class TextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.token=nn.Embedding(V,D)
        self.pos=nn.Embedding(WINDOW,D)
        self.blocks=nn.ModuleList([Block() for _ in range(DEPTH)])
        self.head=Linear(D,V)
        for name,p in self.named_parameters():
            std=.02
            if name=="pos.weight": std=.006
            if name.endswith(("out.weight","down.weight")): std=.02/(2*DEPTH)**.5
            nn.init.normal_(p,std=std)
    def forward(self,ids):
        z=self.token(ids)+self.pos.weight[:ids.shape[1]]
        for layer in self.blocks: z=layer(z)
        return self.head(F.rms_norm(z,(D,),eps=1e-5))
    def set_quant(self,on):
        for m in self.modules():
            if isinstance(m,Linear): m.quant=on
    @torch.no_grad()
    def export(self,path):
        a={"vocab":VOCAB,"heads":HEADS,"depth":DEPTH,"window":WINDOW,"q":Q,
           "token":self.token.weight.cpu().numpy(),"pos":self.pos.weight.cpu().numpy()}
        for name,m in self.named_modules():
            if isinstance(m,Linear):
                w=m.weight
                s=wscale(w)
                a[name+".weight"]=snap(w,s,-Q,Q).to(torch.int8).cpu().numpy()
                a[name+".scale"]=s.squeeze(1).cpu().numpy()
        # Write a complete checkpoint atomically to permit independent tests.
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**a)
        tmp.replace(path)

def main(args):
    torch.manual_seed(args.seed)
    assert torch.cuda.is_available()
    dev="cuda"
    torch.backends.cuda.matmul.allow_tf32=True
    model=TextNet().to(dev)
    print(json.dumps(dict(device=torch.cuda.get_device_name(),torch=torch.__version__,seed=args.seed,
                         params=sum(p.numel() for p in model.parameters()),vocab=V,steps=args.steps,
                         quant_start=args.quant_start,window=WINDOW,batch=args.batch)),flush=True)
    with np.load(args.data) as f:
        train=torch.tensor(f["train"],dtype=torch.long,device=dev)
        valid=torch.tensor(f["val"],dtype=torch.long,device=dev)
    weights=[p for p in model.parameters() if p.ndim==2]
    opt=torch.optim.AdamW(weights,lr=args.lr,betas=(.9,.95),weight_decay=.04,fused=True)
    seq=torch.arange(WINDOW+1,device=dev)
    @torch.no_grad()
    def val():
        model.eval()
        values=[]
        for start in range(0,1024,64):
            a=valid[start*WINDOW:(start+64)*WINDOW+1].unfold(0,WINDOW+1,WINDOW)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                values.append(F.cross_entropy(model(a[:,:-1]).flatten(0,1),a[:,1:].reshape(-1)))
        model.train()
        return torch.stack(values).mean().item()/math.log(2)
    t=time.monotonic()
    best=100.
    logs=[]
    for step in range(1,args.steps+1):
        if step==args.quant_start: model.set_quant(True)
        phase=min(1.,step/args.steps)
        lr=args.lr*min(step/250.,1.)*(.09+.91*(1+math.cos(math.pi*phase))*.5)
        opt.param_groups[0]["lr"]=lr
        starts=torch.randint(0,len(train)-WINDOW,(args.batch,1),device=dev)
        a=train[starts+seq]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            logits=model(a[:,:-1])
            loss=F.cross_entropy(logits.flatten(0,1),a[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        logs.append(loss.detach())
        if step in (1,args.quant_start-1,args.quant_start,args.steps) or step%500==0:
            score=val()
            if step>=args.quant_start and score<best:
                best=score
                model.export(args.out)
            train_bpc=torch.stack(logs).mean().item()/math.log(2)
            logs=[]
            print(json.dumps(dict(step=step,qat=step>=args.quant_start,lr=lr,train_bpc=train_bpc,
                            val_bpc=score,seconds=round(time.monotonic()-t,3),
                            peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,2))),flush=True)
            if not math.isfinite(score): raise ArithmeticError("Nonfinite validation loss")
    assert best<100

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="work/books.npz")
    p.add_argument("--out",type=Path,default=Path("work/textnet.npz"))
    p.add_argument("--steps",type=int,default=12000)
    p.add_argument("--quant-start",type=int,default=7201)
    p.add_argument("--seed",type=int,default=24681)
    p.add_argument("--lr",type=float,default=.0018)
    p.add_argument("--batch",type=int,default=64)
    main(p.parse_args())
