"""Warm, single-sequence latency for the same checkpoint on CPU, CUDA and video.

Each prompt gets a fresh cache. Time to first token includes tokenization and
prompt processing. Decode measures all subsequent tokens and the final readback.
The exact arithmetic checks and model loading are outside warm timing.
"""
import argparse
from contextlib import ExitStack, nullcontext
import gc
import hashlib
import math
import os
from pathlib import Path
import statistics
import time

import numpy as np
import sentencepiece as sp
import torch

from bench_story import prompt
from board_guard import Isolated
from codec import local
from novel import linear, log, restore, sample
from prose_eval import Reference, Story, diff


def cpu_name():
    return next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                 if s.startswith("model name")), "unknown")


def cpu_model(path, vocab):
    with np.load(path, allow_pickle=False) as f:
        arch = str(f["arch"]) if "arch" in f else "novel"
        step = int(f["step"])
    if arch == "folio":
        from folio import restore as load
        m, stem = load(path, vocab, None, device="cpu")
    elif arch == "novel":
        m, stem = restore(path, vocab, None, device="cpu")
        stem = Reference(stem.w)
    else:
        raise ValueError("Expected a subword transformer")
    return m, stem, step


@torch.no_grad()
def run(args, path, vocab, tokenizer, inputs, mode, board):
    cpu = mode == "cpu"
    sync = (lambda: None) if cpu else torch.cuda.synchronize
    with ExitStack() as stack:
        if not cpu:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        if cpu:
            model, stem, step = cpu_model(path, vocab)
            op, state = linear, lambda: {}
        else:
            s = Story(stack, path, vocab, "cuda" if mode == "cuda-bf16" else mode,
                      verify=False, bits=args.bits, groups=args.groups, native=True, tight=True)
            model, stem, step, op, state = s.model, s.stem, s.step, s.proj, s.stats
        sync()
        load = time.perf_counter()-t0
        trials = []
        for i, text in enumerate([inputs[-1], inputs[0], *inputs]):
            times = []
            def first(n):
                sync()
                times.append((time.perf_counter(), n))
            before = state()
            sync()
            t0 = time.perf_counter()
            with (torch.autocast("cuda", dtype=torch.bfloat16) if mode == "cuda-bf16" else nullcontext()):
                ids = sample(model, stem, tokenizer, text, args.decode+1, 0., 1411,
                             op, op, return_ids=True, first_token=first)
            sync()
            end = time.perf_counter()
            stats = diff(state(), before)
            if not cpu:
                s.check()
                board.check()
            if len(ids) != args.decode+1 or not all(4 <= x < 8192 for x in ids):
                raise ArithmeticError("Incorrect generated token count or range")
            tm, n = times[0]
            if n != args.input or n+args.decode > model.window:
                raise ArithmeticError("Prompt changed or context rollover in timing")
            if i == 0:
                cold = (end-t0)*1000
            if i < 2:
                continue
            trials.append(dict(ttft_ms=(tm-t0)*1000, decode=args.decode/(end-tm),
                               total_ms=(end-t0)*1000, ids=ids, **stats))
        if mode in ("hybrid", "video"):
            ref = s.reference_linear()
            for row, text in zip(trials, inputs, strict=True):
                gold = sample(model, s.ref, tokenizer, text, args.decode+1, 0., 1411, ref, ref, return_ids=True)
                if gold != row["ids"]:
                    raise ArithmeticError(f"{mode} diverged from its CUDA control")
        med = {k:statistics.median(row[k] for row in trials) for k in ("ttft_ms", "decode", "total_ms")}
        if not all(math.isfinite(v) and v > 0 for v in med.values()):
            raise ArithmeticError("Invalid latency")
        log(phase="timing", mode=mode, step=step, context=model.window,
            dtype="bf16" if mode == "cuda-bf16" else "quantized" if mode in ("quant", "video") else "fp32",
            load_ms=load*1000, cold_ms=cold, warmup=2, medians=med, trials=trials,
            peak_MiB=None if cpu else torch.cuda.max_memory_allocated()/2**20,
            checked_ids=len(trials)*(args.decode+1) if mode in ("hybrid", "video") else 0)
        return [r["ids"] for r in trials]


def main(args):
    if not 6 <= args.trials <= 9 or args.decode < 1 or args.input < 1 or \
            args.input+args.decode > 512 or not 1 <= args.threads <= len(os.sched_getaffinity(0)):
        raise ValueError("Invalid timing configuration")
    cpu = "cpu" in args.modes
    if cpu:
        if args.modes != ["cpu"]:
            raise ValueError("Time the CPU in its own process")
        os.nice(8)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    path, vocab = local(args.model), local("prose.model")
    tok = sp.SentencePieceProcessor(model_file=str(vocab))
    inputs = [prompt(tok, i, args.input) for i in range(args.trials)]
    if len(set(inputs)) != args.trials:
        raise ValueError("Duplicated prompts")
    with path.open("rb") as fh:
        sha = hashlib.file_digest(fh, "sha256").hexdigest()
    with (nullcontext() if cpu else Isolated()) as board:
        log(phase="start", model=path.name, sha256=sha, samples=args.trials, input=args.input, decode=args.decode,
            temperature=0., threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
            cpu=cpu_name(), device="cpu" if cpu else torch.cuda.get_device_name(), torch=torch.__version__,
            bits=args.bits, groups=args.groups, prompts=inputs, modes=args.modes)
        ids = {}
        for mode in args.modes:
            output = run(args, path, vocab, tok, inputs, mode, board)
            if mode in ids and output != ids[mode]:
                raise ArithmeticError("Repeated control generated different IDs")
            ids[mode] = output
            gc.collect()
            if not cpu:
                torch.cuda.empty_cache()
        for x, y in (("cuda", "hybrid"), ("quant", "video")):
            if x in ids and y in ids and ids[x] != ids[y]:
                raise ArithmeticError("Hardware and control generated different IDs")
        log(phase="done", isolation=board.summary() if board else None, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="novel.npz")
    p.add_argument("--modes", nargs="+", choices=("cpu", "cuda", "cuda-bf16", "hybrid", "quant", "video"),
                   default=["cuda", "hybrid", "cuda", "quant", "video", "quant", "cuda-bf16"])
    p.add_argument("--input", type=int, default=8)
    p.add_argument("--decode", type=int, default=8)
    p.add_argument("--trials", type=int, default=7)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bits", type=int, default=8)
    p.add_argument("--groups", type=int, default=4)
    main(p.parse_args())
