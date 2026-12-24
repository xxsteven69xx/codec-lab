"""A paired continuation study. All prompts are handcrafted; no training data is loaded."""
import argparse
from contextlib import ExitStack
import math
import statistics

import torch
import torch.nn.functional as F

from chapter import digest
from codec import local
from novel import avoid_phrases, continuation, log, sample
from prose_eval import Story
from validate_story import PROMPTS


def repeats(sequence, n):
    fragments = [tuple(sequence[i:i+n]) for i in range(len(sequence)-n+1)]
    return len(fragments)-len(set(fragments))


def check_penalties():
    """Direct suffix enumeration, including overlapping and evicted matches."""
    sequences = [[1], [1, 2], [4]*9, [1, 2, 3, 4, 5, 2, 3], [1, 2, 3, 4, 1, 2, 3],
                 [1, 2, 3, 4]+[9]*260+[1, 2, 3], [1, 2, 3, 4, 2, 3, 4, 1, 2, 3]]
    for ids in sequences:
        x = torch.tensor([ids], device="cuda")
        expected = [0.]*12
        for m, amount in ((2,.5),(3,2.)):
            for j in range(max(0, len(ids)-256), len(ids)-m):
                if ids[j:j+m] == ids[-m:]:
                    expected[ids[j+m]] = -amount
        got = avoid_phrases(torch.zeros((1,12), device="cuda"), x, 1.)
        if got[0].tolist() != expected:
            raise ArithmeticError("Incorrect n-gram discount")


@torch.no_grad()
def loss(s, prompt, ids):
    """Score generated tokens under the unpenalized, memory-free base model."""
    start = s.tok.encode(prompt)
    seq = torch.tensor([start+ids], device="cuda")
    if seq.size(1)-1 > s.model.window:
        raise ValueError("Keep prompt and answer inside a single scoring window")
    x = seq[:, :-1]
    z = s.model(x, s.stem.forward(s.model.codes(x)), proj=s.proj, head=s.proj)
    return F.cross_entropy(z[0, len(start)-1:], seq[0, len(start):]).item()


def summarize(rows):
    return dict(generations=len(rows), targets=sum(r["tokens"] for r in rows),
                nll=statistics.mean(r["nll"] for r in rows),
                **{k:sum(r[k] for r in rows) for k in ("repeat_4", "repeat_6", "word_3", "words")})


@torch.no_grad()
def main(a):
    if a.seeds < 1 or not 0 < a.temperature <= 1.5 or a.strength[0] != 0:
        raise ValueError("Start with a zero-penalty control and use positive temperatures")
    torch.set_float32_matmul_precision("highest")
    if a.budget:
        if torch.cuda.mem_get_info()[0] < (a.budget+2048)*2**20:
            raise RuntimeError("Insufficient headroom")
        torch.cuda.set_per_process_memory_fraction(a.budget*2**20/torch.cuda.get_device_properties(0).total_memory)
    check_penalties()
    path = local(a.model)
    mem = local(a.memory) if a.memory else None
    with ExitStack() as stack:
        s = Story(stack, path, local("prose.model"), a.mode, verify=True, memory=mem)
        if s.video:
            s.video.fixed_rows = 8
        log(model=a.model, sha256=digest(path), memory=a.memory, memory_sha256=digest(mem) if mem else None,
            step=s.step, mode=s.mode, length=a.length, seeds=a.seeds, temperature=a.temperature,
            repetition=a.repetition, strength=a.strength,
            protocol="Fixed seeds; duplicate n-grams within each sample, base NLL on generated IDs")
        baseline = None
        for strength in a.strength:
            runs = []
            for j in range(a.seeds):
                for i, prompt in enumerate(PROMPTS):
                    seed = a.seed+1009*j+i
                    args = (s.tok, prompt, a.length, a.temperature, seed)
                    kw = dict(return_ids=True, repetition=a.repetition, phrase=strength)
                    ids = sample(s.model, s.stem, *args, s.proj, s.proj, memory=s.memory, **kw)
                    if s.video:
                        replay = sample(s.model, s.ref, *args, memory=s.memory.reference() if s.memory else None, **kw)
                        if ids != replay:
                            raise ArithmeticError("Video and CUDA generation differ")
                    score = loss(s, prompt, ids)
                    text = continuation(s.tok, ids)
                    words = text.lower().split()
                    if not math.isfinite(score) or len(ids) != a.length:
                        raise ArithmeticError("Bad continuation")
                    row = dict(phrase=strength, prompt=prompt, seed=seed, tokens=len(ids), sample=text, nll=score,
                               words=len(words), repeat_4=repeats(ids,4), repeat_6=repeats(ids,6),
                               word_3=repeats(words,3))
                    runs.append(row)
                    log(**row)
            summary = summarize(runs)
            if baseline is None:
                baseline = summary
            ok = (summary["repeat_4"] <= .7*baseline["repeat_4"] and summary["word_3"] < baseline["word_3"]
                  and summary["nll"] <= baseline["nll"]+.15)
            s.check()
            log(summary=True, phrase=strength, meets_thresholds=ok, **summary)
        log(done=True, errors=0, peak_MiB=torch.cuda.max_memory_allocated()/2**20, counters=s.stats())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="novel.npz")
    p.add_argument("--memory")
    p.add_argument("--mode", choices=("cuda","hybrid"), default="cuda")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--seed", type=int, default=118)
    p.add_argument("--strength", type=float, nargs="+", default=[0.,.5,1.,1.5])
    p.add_argument("--repetition", type=float, default=.13)
    p.add_argument("--temperature", type=float, default=.75)
    p.add_argument("--length", type=int, default=192)
    p.add_argument("--budget", type=int)
    main(p.parse_args())
