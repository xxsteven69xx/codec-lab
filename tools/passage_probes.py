"""Measure recall with distractor passages from each validation book on Tower.

Reuse the same passage in both directions of every forced-choice pair.
Only counts and log-odds leave the lab. The repeated pairs are correlated;
report the number of distinct templates separately from the number of trials.
"""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

import numpy as np
import torch

from chapter import Chapter, digest
from codec import local
from novel import log
from prose_eval import Story
from story_probes import compare, PROBES, ROLES


def summarize(rows):
    total = {k:sum(r[k] for r in rows) for k in ("correct", "choices", "both", "pairs", "positive_pair_effect")}
    total["mean_log_odds"] = sum(r["mean_log_odds"]*r["choices"] for r in rows)/total["choices"]
    if not math.isfinite(total["mean_log_odds"]):
        raise ArithmeticError("Nonfinite probe score")
    return total


@torch.no_grad()
def main(a):
    if a.passages < 1 or a.passages > 8 or min(a.fill) < 0 or max(a.fill) > 32768:
        raise ValueError("Use 1–8 passages per validation book and filler lengths up to 32768")
    torch.set_float32_matmul_precision("highest")
    if a.budget:
        if torch.cuda.mem_get_info()[0] < (a.budget+2048)*2**20:
            raise RuntimeError("Insufficient headroom for passage probes")
        torch.cuda.set_per_process_memory_fraction(a.budget*2**20/torch.cuda.get_device_properties(0).total_memory)
    books = sorted((r for r in json.loads((a.data/"index.json").read_text()) if r["split"] == "val"),
                   key=lambda r:r["offset"])
    if {r["id"] for r in books} != {"10029", "2641", "289"}:
        raise ValueError("Unexpected validation split")
    raw = np.memmap(a.data/"val.bin", dtype="<i2", mode="r")
    groups = tuple(ROLES) if a.roles else ("name", "attribute", "binding")
    bank = ROLES if a.roles else PROBES
    path = local(a.model)
    with ExitStack() as stack:
        s = Story(stack, path, local("prose.model"), "cuda")
        models, hashes = {"base":None}, {}
        for file in a.memory:
            weights = local(file)
            if weights.stem in models:
                raise ValueError("Duplicate memory name")
            models[weights.stem] = Chapter.restore(weights, path, None, s.model.embed.weight.size(1))
            hashes[weights.stem] = digest(weights)
        log(model=a.model, sha256=digest(path), step=s.step, memories=hashes, mode="cuda",
            window=s.model.window, templates=sum(len(bank[k]) for k in groups), roles=a.roles,
            protocol="Counterbalanced forced choices with verbatim distractor IDs between fact and query",
            split="val", books=[r["id"] for r in books], passages_per_book=a.passages)
        for n in a.fill:
            totals = {key:{group:[] for group in groups} for key in models}
            for book in (books if n else books[:1]):
                margin = book["tokens"]-2-n
                if margin < 0:
                    raise ValueError("Book is shorter than the passage")
                for j in range(a.passages if n else 1):
                    start = book["offset"]+1+margin*(2*j+1)//(2*a.passages)
                    passage = raw[start:start+n].tolist()
                    if len(passage) != n:
                        raise ArithmeticError("Truncated validation stream")
                    for kind in groups:
                        result = compare(s, kind, n, models, inserted=passage)
                        for key, stats in result.items():
                            totals[key][kind].append(stats)
                        log(book=book["id"], index=j, offset=start-book["offset"], intervening_tokens=n,
                            probe=kind, results=result)
            for key, group in totals.items():
                values = {kind:summarize(stats) for kind,stats in group.items()}
                log(summary=True, memory=key, intervening_tokens=n, groups=values,
                    **summarize(values.values()))
        log(done=True, peak_MiB=torch.cuda.max_memory_allocated()/2**20, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="novel.npz")
    p.add_argument("--data", type=Path, default=Path("work/shelf"))
    p.add_argument("--memory", nargs="+", required=True)
    p.add_argument("--fill", type=int, nargs="+", default=[96, 448, 896, 1792, 3584])
    p.add_argument("--passages", type=int, default=2)
    p.add_argument("--roles", action="store_true", help="Query both subjects of each premise")
    p.add_argument("--budget", type=int)
    main(p.parse_args())
