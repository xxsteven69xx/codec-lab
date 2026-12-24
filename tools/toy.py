"""Start with exact arithmetic, deliberately vary registration, then learn a toy template."""
import json, gzip
import numpy as np
from codec import Motion, local

def test(q,anchor):
    rng=np.random.default_rng(103)
    w=rng.integers(-q,q+1,(64,256),dtype=np.int8)
    b=64
    errors=flags=accepted_errors=total=maxerr=0
    with Motion(b,w,q,anchor) as layer:
        for trial in range(8):
            x=rng.choice(np.array([-1,1],np.int8),size=(b,256))
            if trial==0:
                x[0]=1
                x[1]=-1
            costs,f=layer.raw(x*q)
            target=(256*q - x.astype(np.int32) @ w.T)*8
            delta=np.abs(costs-target)
            total+=delta.size
            flags+=int(np.count_nonzero(f))
            errors+=int(np.count_nonzero(delta))
            accepted_errors+=int(np.count_nonzero((f==0)&(delta!=0)))
            maxerr=max(maxerr,int(delta.max()))
        print(json.dumps(dict(q=q,anchor=anchor,outputs=total,flagged=flags,errors=errors,
                      unflagged_errors=accepted_errors,max_cost_error=maxerr,**layer.counters())),flush=True)
        if q<=3 and anchor==127-16*q: assert errors==flags==0

def toy():
    # Training split only; the reserved final test set remains untouched.
    data=np.frombuffer(gzip.open(local("train-images-idx3-ubyte.gz")).read(),np.uint8,offset=16)
    y=np.frombuffer(gzip.open(local("train-labels-idx1-ubyte.gz")).read(),np.uint8,offset=8)
    x=data[:4096*784].reshape(-1,14,2,14,2).mean((2,4))
    x=np.pad(x,((0,0),(1,1),(1,1))).reshape(-1,256)
    x=np.rint(x*(6/255)-3).astype(np.int8)
    w=np.stack([np.rint(x[:3072][y[:3072]==c].mean(0)) for c in range(10)]).astype(np.int8)
    with Motion(64,w) as layer:
        result=layer.distances(x[3072:])
        exact=np.abs(x[3072:,None]-w).sum(-1)
        assert np.array_equal(result,exact)
        print(json.dumps(dict(model="10_templates",train=3072,validation=1024,exact=int(result.size),
            accuracy=float((result.argmin(1)==y[3072:4096]).mean()),**layer.counters())))

if __name__=="__main__":
    for q in range(1,8): test(q,127-16*q)
    for anchor in [0,8,16,32]: test(3,anchor)
    toy()
