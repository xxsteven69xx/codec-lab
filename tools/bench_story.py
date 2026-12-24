"""C1 end-to-end timing for a fixed prompt panel with a fresh cache per request."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import statistics
import time

import numpy as np
import torch

from board_guard import Isolated
from codec import local
from novel import continuation, log, sample
from prose_eval import Story, diff

# Short prompts written for this harness. No excerpt from any book is needed.
PANEL = (
    "When the door opened, I saw",
    "It was late in the evening when",
    "There was a letter on the table",
    "The first thing I noticed was",
    "I put my hand into my pocket",
    "She looked up at me and said",
    "He was the only man in the",
    "On the next day we were",
    "A little before night we saw",
)
TAIL = (" that there had been a great change in the weather. The old man who stood "
        "by the window had seen it first. He could see the road from where he stood. "
        "The light was already gone from the river and the last of the boats had "
        "reached the shore. Nobody spoke until the clock had struck.")


def prompt(t, i, n):
    text = PANEL[i%len(PANEL)]+TAIL*8
    if n:
        # The tokenizer can merge a truncated fragment on re-encode. Choose
        # a clean round trip and verify before starting the timer.
        ids = t.encode(text)
        for j in range(0, 20):
            text = t.decode(ids[j:j+n])
            if len(t.encode(text)) == n:
                return text
        raise RuntimeError("Panel has no exact prefix at the requested length")
    return PANEL[i%len(PANEL)]


def repeat_fraction(ids):
    words = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    return 1-len(set(words))/max(1, len(words)) if words else 0.


@torch.no_grad()
def run(cfg, board):
    base, vocab = local(cfg["model"]), local("prose.model")
    digest = hashlib.sha256(base.read_bytes()).hexdigest()
    if digest != cfg["sha256"]:
        raise RuntimeError("Checkpoint changed during the experiment")
    rows = []
    with ExitStack() as stack:
        start = time.perf_counter()
        s = Story(stack, base, vocab, mode=cfg["mode"], verify=False, parallel=cfg["parallel"],
                  groups=cfg["groups"], bits=cfg["bits"], tight=cfg["tight"], native=cfg["native"])
        torch.cuda.synchronize()
        loaded = time.perf_counter()-start
        ref = s.reference_linear()
        count, n = cfg["decode"], cfg["input"]
        if not 1 <= count < 256 or n+count > 256:
            raise ValueError("A timing trial must fit in one context")
        inputs = [prompt(s.tok, i, n) for i in range(cfg["trials"])]
        if len(inputs) != len(set(inputs)):
            raise ValueError("Duplicate prompts")
        cold = s.generate(inputs[0], length=2, seed=717, temperature=0., compare=True)
        warm = s.generate(inputs[-1], length=4, seed=729, temperature=.78, compare=True)
        start_state = board.check()
        before = s.stats()
        for i, p in enumerate(inputs):
            args = (s.tok, p, count+1, cfg["temperature"], 51021+i)
            stamps = []
            def first(size):
                torch.cuda.synchronize()
                stamps.append((time.perf_counter(), size))
            joules = board.energy()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ids = sample(s.model, s.stem, *args, s.proj, s.proj, return_ids=True, first_token=first)
            torch.cuda.synchronize()
            tf = time.perf_counter()
            end = board.energy()
            s.check()
            tm, size = stamps[0]
            if (n and n != size) or len(ids) != count+1:
                raise ArithmeticError("Wrong prompt or completion length")
            state = board.check()
            gold = sample(s.model, s.ref, *args, ref, ref, return_ids=True)
            if ids != gold:
                raise ArithmeticError("Timed generation diverged from the reference")
            if not continuation(s.tok, ids).strip() or (count >= 5 and len(set(ids)) == 1):
                raise ArithmeticError("Empty or constant output")
            rows.append(dict(input_tokens=size, ttft_ms=(tm-t0)*1000, prefill=size/(tm-t0),
                             decode=count/(tf-tm), total_ms=(tf-t0)*1000, ids=ids,
                             repeat4=repeat_fraction(ids), video_MHz=state["video_MHz"],
                             gpu_MHz=state["gpu_MHz"], encoder_pct=state.get("encoder_pct"),
                             board_mJ=(end-joules) if end is not None and joules is not None else None))
        stats = diff(s.stats(), before)
        log(phase="measurement", config=cfg, step=s.step, model_load_ms=loaded*1000,
            cold_two_token_ms=cold["ms"], warm_four_token_ms=warm["ms"], rows=rows,
            medians={key:statistics.median(r[key] for r in rows)
                     for key in ("decode", "prefill", "ttft_ms", "total_ms", "repeat4")},
            greedy_checked=cold["checked_tokens"], tokens_checked=len(rows)*(count+1),
            counters=stats, start=start_state, end=board.check(),
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("configs", help="A JSON list of bracketed configurations")
    a = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(3418)
    with Isolated() as board:
        for cfg in json.loads(a.configs):
            run(cfg, board)
            torch.cuda.empty_cache()
        log(phase="completed", device=torch.cuda.get_device_name(), torch=torch.__version__,
            isolation=board.summary())
