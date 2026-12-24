"""Compare fixed windows, the sampler's half-window replay and rolling RoPE.

Score every target exactly once, in order. Transformer KV state, video taps
and learned retrieval are reset at book and exclusion boundaries. The only
data exported by this experiment are counts and aggregate scores.
"""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from book_windows import audit, chunks
from chapter import digest, uncertainty
from codec import local
from novel import dataset, log
from prose_eval import Story, diff


def segments(length, window, replay):
    """Source intervals and number of reprocessed tokens to exclude from scoring."""
    first = 0
    while first < length:
        overlap = window//2-1 if replay and first else 0
        start = first-overlap
        end = min(length, start+window)
        yield start, end, overlap
        first = end


def hidden_states(s, ids, policy):
    w = s.model.window
    rolling = policy not in ("reset", "replay")
    if rolling:
        if s.arch != "folio" or not policy.isdecimal():
            raise ValueError("Use reset, replay or a nonnegative prefix count for rotary models")
        cache = s.model.rolling(int(policy))
        hist = torch.zeros((len(ids), s.stem.history, s.model.channels), device=ids.device, dtype=torch.int32)
    else:
        cache = None
    for a, b, overlap in segments(ids.size(1), w, policy == "replay"):
        x = ids[:, a:b]
        bits = s.model.codes(x)
        if rolling:
            feat, hist = s.stem.forward(bits, hist)
        else:
            feat = s.stem.forward(bits)
        h = s.model(x, feat, cache, proj=s.proj, hidden=True)
        yield a+overlap, b, h[:, overlap:]
    if rolling and cache.seen != ids.size(1):
        raise ArithmeticError("Incorrect number of streaming positions")


def evaluate(s, seq, policy):
    mem = s.memory
    if mem:
        hist = torch.zeros((1, mem.stem.history, mem.stem.channels), device=seq.device, dtype=torch.int32)
    past, end = None, 0
    scored = []
    for a, b, h in hidden_states(s, seq[None, :-1], policy):
        if end != a or h.size(1) != b-a:
            raise ArithmeticError("Gap or duplicate in scored stream")
        end = b
        y = seq[None, a+1:b+1]
        logits = s.proj(h, s.model.embed.weight).float()
        base = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
        if mem:
            feat, hist = mem.stem.forward(mem.bits(h), hist)
            d = {}
            loss, gate, past = mem.teacher(feat, y, base, uncertainty(logits), past,
                                            logits=logits, ids=seq[None, a:b], diagnostics=d)
            hits, direct = d["prediction"] == y, d["base"] == y
            error = d["error"]
        else:
            gate = error = torch.zeros_like(base)
            loss = base
            hits = direct = logits.argmax(-1) == y
        scored.append(torch.stack((base, loss, direct, hits, gate, error)).squeeze(1))
    if end != len(seq)-1:
        raise ArithmeticError("Incomplete stream")
    return torch.cat(scored, 1)


def summary(values):
    n = values.size(1)
    base, nll, direct, hits, gate, _ = values.double().sum(1).tolist()
    error = values[5].amax().item()
    if not (math.isfinite(base+nll+gate) and error < 5e-5):
        raise ArithmeticError("Invalid memory distribution")
    return dict(targets=n, nll=nll/n, base=base/n, delta=(nll-base)/n,
                perplexity=math.exp(nll/n), base_perplexity=math.exp(base/n),
                correct=int(hits), base_correct=int(direct), top1=hits/n, base_top1=direct/n,
                max_nll_error=error, mean_gate=gate/n)


@torch.no_grad()
def main(a):
    if a.limit < 0 or (a.limit and a.split != "val") or len(set(a.policies)) != len(a.policies):
        raise ValueError("Use unique policies and limit validation only")
    if a.budget:
        if torch.cuda.mem_get_info()[0] < (a.budget+2048)*2**20:
            raise RuntimeError("Insufficient headroom")
        torch.cuda.set_per_process_memory_fraction(a.budget*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.set_float32_matmul_precision("highest")
    rows = sorted((r for r in json.loads((a.data/"index.json").read_text()) if r["split"] == a.split),
                  key=lambda r:r["offset"])
    cover = audit(a.data, rows, a.strict)
    raw = dataset(a.data, a.split)
    path = local(a.model)
    mem = local(a.memory) if a.memory else None
    with ExitStack() as stack:
        s = Story(stack, path, local("prose.model"), a.mode, verify=True, memory=mem)
        if s.video:
            s.video.fixed_rows = 256
        w = s.model.window
        log(model=a.model, sha256=digest(path), step=s.step, mode=s.mode, memory=a.memory,
            memory_sha256=digest(mem) if mem else None, window=w, split=a.split, strict=a.strict,
            limit_per_book=a.limit, policies=a.policies,
            protocol="Sequential book scoring; exclude replayed tokens, retain video taps when rolling")
        for policy in a.policies:
            all_scores, bands = [], [[] for _ in range(4)]
            excluded = 0
            before = s.stats()
            for r in rows:
                n = r["tokens"]-2
                seq = raw[r["offset"]:r["offset"]+n+2].long()
                if len(seq) != n+2 or int(seq[0]) != 1 or int(seq[-1]) != 2:
                    raise ArithmeticError("Unexpected book boundary")
                n = min(n, a.limit) if a.limit else n
                parts = chunks(n, w, cover.get(r["id"], ()))
                if not parts:
                    raise ArithmeticError("Empty book")
                book = []
                for start, count in parts:
                    values = evaluate(s, seq[start:start+count+1], policy)
                    book.append(values)
                    for j, v in enumerate(values.tensor_split(4, dim=1)):
                        bands[j].append(v)
                scores = torch.cat(book, 1)
                omitted = n-scores.size(1)
                s.check()
                log(policy=policy, book=r["id"], excluded=omitted, spans=len(parts), **summary(scores))
                all_scores.append(scores)
                excluded += omitted
            log(summary=True, policy=policy, split=a.split, books=len(rows), excluded=excluded,
                **summary(torch.cat(all_scores, 1)), quartiles=[summary(torch.cat(b, 1)) for b in bands],
                counters=diff(s.stats(), before), errors=0)
        log(done=True, peak_MiB=torch.cuda.max_memory_allocated()/2**20, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="folio.npz")
    p.add_argument("--memory")
    p.add_argument("--mode", choices=("cuda", "hybrid", "quant"), default="cuda")
    p.add_argument("--data", type=Path, default=Path("work/shelf"))
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--budget", type=int)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--policies", nargs="+", default=["reset", "replay", "0", "1", "4", "16"])
    main(p.parse_args())
