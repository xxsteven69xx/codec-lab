"""Quantify shared token sequences for the original training stream without exporting text.

Compare the old split against every 32-token span in the held-out books.
The fast pass uses stride 16 on training and stride 1 on held-out; the exact
pass scans every training token. Only numeric intervals leave Tower.
"""
import argparse
import json
from pathlib import Path
import time

from prose import OUT, log


def merge(pairs):
    merged = []
    for a, b in sorted(pairs):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def scan(stride, directory):
    start = time.perf_counter()
    meta = json.loads((directory/"index.json").read_text())
    sources = {}
    spans = {}
    hits = {}
    for row in meta:
        if row["split"] == "train":
            continue
        k = row["id"]
        with (directory/(row["split"]+".bin")).open("rb") as f:
            f.seek((row["offset"]+1)*2)
            data = f.read((row["tokens"]-2)*2)
        sources[k] = data
        hits[k] = []
        for pos in range(0, len(data)-63, 2):
            spans.setdefault(data[pos:pos+64], []).append((k, pos))
    train = set()
    for shard in sorted({row.get("shard", -1) for row in meta if row["split"] == "train"}):
        name = "train.bin" if shard == -1 else f"train-{shard:02}.bin"
        for row in (r for r in meta if r["split"] == "train" and r.get("shard", -1) == shard):
            with (directory/name).open("rb") as f:
                f.seek((row["offset"]+1)*2)
                data = f.read((row["tokens"]-2)*2)
            for pos in range(0, len(data)-63, 2*stride):
                matches = spans.get(data[pos:pos+64])
                if not matches:
                    continue
                train.add(row["id"])
                for k, other in matches:
                    held = sources[k]
                    left, right = 0, 64
                    while pos+left and other+left and data[pos+left-2:pos+left] == held[other+left-2:other+left]:
                        left -= 2
                    while (pos+right < len(data) and other+right < len(held) and
                           data[pos+right:pos+right+2] == held[other+right:other+right+2]):
                        right += 2
                    hits[k].append(((other+left)//2, (other+right)//2))
    intervals = {k:merge(v) for k,v in hits.items()}
    out = dict(minimum=31+stride, stride=stride, train_ids=sorted(train), intervals=intervals)
    for row in meta:
        if row["split"] == "train":
            continue
        ranges = intervals[row["id"]]
        log(id=row["id"], split=row["split"], targets=row["tokens"]-2,
            shared=sum(b-a for a,b in ranges), longest=max((b-a for a,b in ranges), default=0),
            intervals=len(ranges))
    name = "overlap" if stride == 1 else "overlap-fast"
    (directory/(name+".json")).write_text(json.dumps(out, separators=(",", ":")))
    prefix = "shelf-" if directory.name == "shelf" else ""
    Path("work/"+prefix+name+".json").write_bytes((directory/(name+".json")).read_bytes())
    log(training_books_with_matches=len(train), minimum=out["minimum"], seconds=time.perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stride", type=int, choices=(1, 16), default=1)
    p.add_argument("--data", type=Path, default=OUT)
    args = p.parse_args()
    scan(args.stride, args.data)
