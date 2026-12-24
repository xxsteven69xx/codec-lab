"""Choose projection precision on validation books, and inspect a fixed prompt panel."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from codec import local
from novel import dataset, linear, log
from prose_eval import Story
from video_linear import Linear


PROMPTS = (
    "When the door opened, I saw",
    '"Where have you been?" asked the old man.',
    "On the following morning the captain",
    "It was raining when we reached the station.",
    'The letter was addressed to Alice, but it was her brother who opened it. "Alice," he said,',
    "The boat had sprung a leak. We had only one bucket between us, and",
    'The locksmith examined the broken key. "There is only one way to open this door,"',
    "I had given my word that I would tell no one. Now my father was asking me",
)


def validation(directory, window, limit, batch):
    rows = sorted((r for r in json.loads((directory/"index.json").read_text()) if r["split"] == "val"),
                  key=lambda r:r["offset"])
    if {r["id"] for r in rows} != {"10029", "2641", "289"}:
        raise ValueError("Unexpected validation panel")
    raw = dataset(directory, "val")
    for row in rows:
        n = row["tokens"]-2
        seq = raw[row["offset"]:row["offset"]+n+2].long()
        if int(seq[0]) != 1 or int(seq[-1]) != 2:
            raise ArithmeticError("Bad book boundary")
        x = F.pad(seq[:n], (0, -n%window), value=3).view(-1, window)
        y = F.pad(seq[1:n+1], (0, -n%window), value=-100).view(-1, window)
        if limit and limit < len(x):
            take = torch.linspace(0, len(x)-2, limit, device="cuda").round().long()
            x, y = x[take], y[take]
        for u, v in zip(x.split(batch), y.split(batch), strict=True):
            yield row["id"], u, v.flatten()


@torch.no_grad()
def precision(args, s):
    # Run the actual temporal branch once and share only its output across the
    # CUDA quantization candidates. Integer equivalence is checked separately.
    panel = []
    w = args.window or s.model.window
    for book, x, target in validation(args.data, w, args.limit, args.batch):
        bits = s.model.codes(x)
        z = s.stem.forward(bits)
        if not torch.equal(z, s.ref.forward(bits)):
            raise ArithmeticError("Incorrect temporal features")
        panel.append((book, x, target, z))
    s.check()
    base = None
    for bits in (0, *args.bits):
        op = Linear(bits=bits) if bits else linear
        stats = {}
        start = time.perf_counter()
        for book, x, target, z in panel:
            if book not in stats:
                stats[book] = torch.zeros(3, dtype=torch.float64, device="cuda")
            logits = s.model(x, z, proj=op, head=op).flatten(0, 1)
            stats[book][0] += F.cross_entropy(logits, target, reduction="none").double().sum()
            stats[book][1] += (logits.argmax(1) == target).sum()
            stats[book][2] += (target != -100).sum()
            del logits
        table = {k:v.tolist() for k, v in stats.items()}
        loss, hits, count = np.sum(list(table.values()), 0)
        score = float(loss/count)
        if base is None:
            base = score
        log(stage="precision", engine="CUDA quantization control" if bits else "CUDA FP32",
            activation_bits=bits or None, weight_limit=40 if bits else None,
            nll=score, perplexity=math.exp(score), delta=score-base, top1=hits/count,
            window=w, targets=int(count), split="val", book_nll={k:v[0]/v[2] for k,v in table.items()},
            seconds=time.perf_counter()-start, **(op.stats() if bits else {}))
        del op
    log(stage="stem", **s.stats(), errors=0)


def samples(args, s):
    for i, prompt in enumerate(PROMPTS):
        r = s.generate(prompt, length=args.length, seed=args.seed+i, temperature=args.temperature,
                       repetition=args.repetition, compare=True, phrase=args.phrase)
        tokens = s.tok.encode(r["sample"])
        fours = list(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
        log(**r, repeated_fourgrams=len(fours)-len(set(fours)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("precision", "samples"))
    p.add_argument("--data", type=Path, default=Path("work/prose"))
    p.add_argument("--model", default="novel.npz")
    p.add_argument("--memory")
    p.add_argument("--mode", default="hybrid", choices=("hybrid", "video", "quant", "cuda"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--window", type=int)
    p.add_argument("--bits", nargs="+", type=int, default=[8, 7, 6, 5, 4])
    p.add_argument("--length", type=int, default=96)
    p.add_argument("--seed", type=int, default=118)
    p.add_argument("--temperature", type=float, default=.75)
    p.add_argument("--repetition", type=float, default=.13)
    p.add_argument("--phrase", type=float, default=0.)
    a = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    path = local(a.model)
    with ExitStack() as stack:
        if a.action == "precision" and a.memory:
            p.error("The precision sweep is for base weights only")
        story = Story(stack, path, local("prose.model"), a.mode, verify=True, bits=a.bits[0],
                      memory=local(a.memory) if a.memory else None)
        log(model=a.model, memory=a.memory, architecture=story.arch, step=story.step,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (precision if a.action == "precision" else samples)(a, story)
