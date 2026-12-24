"""Collect specific public-domain works locally on Tower. No text is uploaded."""
import argparse, gzip, json, re, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path("/data/pre1950")
SPLITS={
    "train":"10002 10008 10021 10025 10027 10037 10038 10041 10045 10046 10049 10050 10052 10062 10064 10067 10068 10083 10084 10086 10094 10102 10110 1013".split(),
    "val":["10029"],
    "test":["10007","10082"],
}
VOCAB=" abcdefghijklmnopqrstuvwxyz.,;:!?'\"-0123456789()\n"
TRANS=str.maketrans({"‘":"'","’":"'","“":'"',"”":'"',"—":" - ","–":"-","…":"...", "_":""})
def clean(text):
    s=unicodedata.normalize("NFKD",text.translate(TRANS)).encode("ascii","ignore").decode().lower()
    s=re.sub(r"\r\n?","\n",s)
    s=re.sub(r"(?<!\n)\n(?!\n)"," ",s)
    s=re.sub(r"[^"+re.escape(VOCAB)+"]"," ",s)
    s=re.sub(" +"," ",s)
    return re.sub(r" *\n[\n ]*","\n",s).strip()

def encode(s):
    return np.fromiter(map(VOCAB.index,s),dtype=np.uint8,count=len(s))

def prepare(path,output):
    need={k:split for split,ids in SPLITS.items() for k in ids}
    assert sum(map(len,SPLITS.values()))==len(need)
    data={}
    manifest=[]
    titles=set()
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for line in f:
            obj=json.loads(line)
            ident=str(obj["id"])
            if ident not in need: continue
            m=obj["metadata"]
            assert m["license"]=="Public Domain" and m["language"]=="en"
            title=m["title"].splitlines()[0]
            assert title not in titles
            titles.add(title)
            a=encode(clean(obj["text"]))
            data[ident]=a
            manifest.append(dict(id=ident,split=need.pop(ident),title=title,characters=len(a)))
            if not need: break
    assert not need,need
    arrays={}
    for split,ids in SPLITS.items():
        pieces=[np.r_[data[i],np.uint8(VOCAB.index("\n"))] for i in ids]
        arrays[split]=np.concatenate(pieces)
        arrays[split+"_lengths"]=np.array(list(map(len,pieces)))
    np.savez_compressed(output,**arrays)
    print(json.dumps({"vocabulary":VOCAB,"books":manifest,"totals":{k:len(arrays[k]) for k in SPLITS}}))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--path",type=Path,default=ROOT/"pre1919_exact.jsonl.gz")
    parser.add_argument("--out",type=Path,default=Path("work/books.npz"))
    args=parser.parse_args()
    prepare(args.path,args.out)
