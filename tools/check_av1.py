"""Run an independent AV1 decoder and a NumPy formula against Tower's NVDEC."""
import json, tempfile
from pathlib import Path
import numpy as np
import templates as t
import tower

def probe(path,bits,taps,inputs):
    wh=inputs.shape[-1]
    shift=0 if bits==8 else 6
    typ="u1" if bits==8 else "<u2"
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        raw=Path(tmp)/"probe.y"
        (inputs.astype(typ)<<shift).tofile(raw)
        tower.put(path,raw)
        proc=tower.run("./av1",path.name,raw.name,"work/filter.y",capture_output=True,text=True)
        tower.fetch("filter.y",raw)
        decoded=np.fromfile(raw,typ).reshape(-1,wh,wh)>>shift
    reference=t.cpu(path,bits)
    baseline_errors=int(np.count_nonzero(decoded[:2]!=reference))
    expected=np.stack([t.wiener(x,taps,bits) for x in inputs])
    err=abs(expected.astype(int)-decoded[2:])
    row=json.loads(proc.stdout)
    row.update(software_decode_errors=baseline_errors,errors=int(np.count_nonzero(err)),
               max_error=int(err.max()),checked=err.size,changed=int(np.count_nonzero(inputs!=decoded[2:])))
    print(json.dumps(row),flush=True)
    assert not row["errors"] and not baseline_errors
    return row

def inputs(bits):
    rng=np.random.default_rng(961)
    n=1<<bits
    a=rng.integers(0,n,(12,256,256),dtype="u1" if bits==8 else "<u2")
    a[1]//=4
    a[2]=0
    a[2,127,127]=n-1
    a[3]=(np.arange(256)[None,:]*(n//256))
    a[4]=n-1
    a[5]=np.indices((256,256)).sum(axis=0)%2*(n-1)
    a[6]=a[0].T
    a[7:10]=0
    a[7,56:58]=n-1
    a[8,0,0]=n-1
    a[9,-1,-1]=n-1
    return a

def run(output):
    tower.put("build/av1")
    results=[]
    for b in [8,10]:
        for name,taps in t.FILTERS.items():
            results.append(probe(Path(f"fixtures/{name}-256-{b}.ivf"),b,taps,inputs(b)))
    Path(output).write_text("".join(json.dumps(row)+"\n" for row in results))

if __name__=="__main__":
    run("results/filters.jsonl")
