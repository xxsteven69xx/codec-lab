"""Shared model names, limits and verified checkpoint metadata for the demo."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


FAMILIES = ("novel", "folio", "atlas", "volume")
STORIES = {"story": ("novel", "hybrid"), "dense": ("novel", "video")}
for _family in FAMILIES[1:]:
    STORIES[_family] = _family, "hybrid"
    STORIES[_family+"-dense"] = _family, "video"


def limits(mode, memory=False):
    if mode == "text":
        return 96, 384
    name, engine = STORIES[mode]
    if engine == "video":
        return 96, 96
    return (12000 if memory else (256 if name == "novel" else 1024)), 768


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect(directory, name):
    """Read the exported architecture and count the actual saved tensors."""
    path = directory/(name+".npz")
    with np.load(path, allow_pickle=False) as f:
        if str(f["tokenizer"]) != sha(directory/"prose.model"):
            raise ValueError("Tokenizer does not match model")
        mat = [k for k in f if k.endswith(".weight") or k in ("stem", "pos")]
        shapes = {k:f[k].shape for k in mat}
        size = sum(int(np.prod(v)) for v in shapes.values())
        dense = sum(len(v) == 2 and k.endswith(".weight") for k, v in shapes.items())
        if name == "novel":
            shape = dict(window=256, depth=12, width=512, channels=16, banks=1)
        else:
            shape = json.loads(str(f["shape"]))
            shape.setdefault("banks", 1)
        if dense != 4*shape["depth"]+1+shape["banks"] or \
                shapes["stem"] != (shape["channels"]*shape["banks"], 256) or \
                shapes["embed.weight"] != (8192, shape["width"]):
            raise ValueError("Unexpected projection count or shape")
        h, v = [next(k for k, pair in STORIES.items() if pair == (name, mode)) for mode in ("hybrid", "video")]
        meta = dict(name=name, step=int(f["step"]), parameters=size, projections=dense, hybrid=h, video=v,
                    window=shape["window"], depth=shape["depth"], banks=shape["banks"],
                    channels=shape["channels"]*shape["banks"], hevc=name != "novel",
                    tokens=int(f["tokens"]) if "tokens" in f else int(f["step"])*32*256)
    meta.update(sha256=sha(path), memory=None)
    return meta


def verify_memory(root, meta, label):
    if not re.fullmatch(r"[a-z0-9-]+", label):
        raise ValueError("Use a simple memory label")
    path = root/"models"/(label+".npz")
    def rows(suffix):
        lines = (root/"results"/(label+"-"+suffix+".jsonl")).read_text().splitlines()
        return list(map(json.loads, lines))
    control, video, checks, dense = map(rows, ("validation", "hardware", "checks", "dense"))
    from chapter_run import qualify
    qualify(video, control)
    digest = sha(path)
    if any(r[0]["sha256"] != meta["sha256"] or r[-1]["memory"] != digest for r in (video, control)):
        raise ValueError("Qualification does not match these weights")
    if sum(r.get("checked_tokens", 0) for r in checks) != 96 or any(r["errors"] for r in checks) \
            or dense[0]["sha256"] != meta["sha256"] or dense[0]["memory"] != path.name \
            or dense[-2]["checked_tokens"] != 6 or not dense[-2]["linear_checked"]:
        raise ValueError("Incomplete replay evidence")
    with np.load(path, allow_pickle=False) as f:
        if str(f["base"]) != meta["sha256"] or int(f["capacity"]) != video[-1]["capacity"]:
            raise ValueError("Memory does not belong to this base")
        return dict(file=path.name, sha256=digest, capacity=int(f["capacity"]),
                    conditional=str(f["arch"]) != "chapter1", video_parameters=int(f["weight"].size),
                    validation_ppl=video[-1]["perplexity"], base_ppl=video[-1]["base_perplexity"],
                    targets=video[-1]["targets"], evidence=label+"-hardware")


def publish(root, name, memory=None, *, default=False):
    path = root/"models/stories.json"
    library = json.loads(path.read_text()) if path.is_file() else {"default":name, "models":{}}
    model = inspect(root/"models", name)
    if memory:
        model["memory"] = verify_memory(root, model, memory)
    library["models"][name] = model
    if default:
        library["default"] = name
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(library, indent=2, sort_keys=True)+"\n")
    tmp.replace(path)
    return model


def files(directory):
    path = directory/"stories.json"
    cfg = json.loads(path.read_text())
    out = [path]
    for name, record in cfg["models"].items():
        if name not in FAMILIES or name != record["name"]:
            raise ValueError("Unknown story checkpoint")
        model = directory/(name+".npz")
        if sha(model) != record["sha256"]:
            raise ValueError("Stale model catalog: "+name)
        out.append(model)
        mem = record["memory"]
        if mem is not None:
            if not re.fullmatch(r"[a-z0-9-]+\.npz", mem["file"]) or sha(directory/mem["file"]) != mem["sha256"]:
                raise ValueError("Stale memory catalog: "+name)
            out.append(directory/mem["file"])
    if cfg["default"] not in cfg["models"]:
        raise ValueError("Missing default checkpoint")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=FAMILIES)
    p.add_argument("--memory", help="Name of a qualified memory")
    p.add_argument("--default", action="store_true")
    args = p.parse_args()
    print(json.dumps(publish(Path(__file__).resolve().parents[1], args.name, args.memory, default=args.default)))
