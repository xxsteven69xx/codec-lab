"""Matched full-size training throughput, including loss, clipping and both updates."""
import argparse
from contextlib import ExitStack
import gc
import math
import statistics
import time
from types import SimpleNamespace

import numpy as np
import torch

from board_guard import Isolated
from folio import Folio, Shape
from folio_video import FolioStem, Pair, TensorOps
from novel import log
from train_folio import Synchronous


def bench(board, args, mode, data):
    shape = Shape(channels=args.channels, depth=args.depth, banks=args.banks)
    reference = mode.startswith("cuda")
    with ExitStack() as stack:
        torch.manual_seed(3120)
        torch.cuda.reset_peak_memory_stats()
        m = Folio(shape).to(data.device)
        params = list(m.parameters())
        opt = torch.optim.AdamW([dict(params=[p for p in params if p.ndim == 2]),
                                 dict(params=[p for p in params if p.ndim == 1], weight_decay=0.)],
                                lr=.0002, betas=(.9, .95), weight_decay=.1, fused=True)
        v = TensorOps() if reference else Pair(stack, False, dual=(mode != "single"))
        s = FolioStem(v, args.channels, banks=args.banks)
        config = SimpleNamespace(batch=args.batch, micro=args.micro,
                                 pipeline=mode in ("overlap", "cuda-pipe", "cuda-graph", "graph"),
                                 graph=mode in ("cuda-graph", "graph"))
        train = Synchronous(m, s, opt, config)
        def run(n, offset):
            for i in range(n):
                loss, grad = train(data[(i+offset)%len(data)], .24)
            torch.cuda.synchronize()
            return loss, grad
        loss, grad = run(4, 0)
        initial = loss.item()
        if not reference:
            v.check()
        before = board.check()
        energy = board.energy()
        rates, powers = [], []
        for trial in range(args.trials):
            t0 = time.perf_counter()
            loss, grad = run(args.steps, 4+trial*args.steps)
            dt = time.perf_counter()-t0
            rates.append(args.steps*args.batch*shape.window/dt)
            state = board.check()
            powers.append(state.get("power_mW"))
        end = board.energy()
        if not reference:
            v.check()
        if not math.isfinite(loss.item()+grad.item()) or not (s.opt.master != s.opt.initial).any():
            raise ArithmeticError("Training failed")
        rate = statistics.median(rates)
        total = args.trials*args.steps*args.batch*shape.window
        log(phase="train", mode=mode, tokens_sec=rate, rates=rates, warmup=4,
            depth=shape.depth, banks=shape.banks, micro=args.micro,
            parameters=sum(p.numel() for p in params)+s.w.numel(),
            dtype="bf16",
            power_mW=powers, initial_loss=initial, last_loss=loss.item(), max_allocated_MiB=
            torch.cuda.max_memory_allocated()/2**20, start=before, end=board.check(),
            mJ_per_token=(end-energy)/total if energy and end else None,
            counters=v.stats())
        return rates


def main(args):
    if args.trials < 6 or args.steps < 1 or args.batch%args.micro:
        raise ValueError("Use six or more trials and whole microbatches")
    torch.set_float32_matmul_precision("highest")
    with Isolated() as board:
        # Identical training inputs (one initial segment, never validation).
        n = 4+args.steps*args.trials
        raw = np.fromfile(args.source, count=n*args.batch*513, dtype="<i2")
        x = torch.as_tensor(raw.reshape(n, args.batch, 513), device="cuda", dtype=torch.long)
        log(phase="start", device=torch.cuda.get_device_name(), torch=torch.__version__,
            batch=args.batch, micro=args.micro, window=512, channels=args.channels, trials=args.trials,
            banks=args.banks, depth=args.depth,
            steps=args.steps, source=args.source, sequence=args.modes, warmup=4,
            timing="Synchronized wall time, resident training batches. Excludes logging and validation.")
        med = []
        variants = ([(mode, args.micro) for mode in args.modes] if not args.sweep else
                    [("overlap", micro) for micro in args.sweep])
        for mode, micro in variants:
            if micro <= 0 or args.batch%micro:
                raise ValueError("Invalid microbatch sweep")
            args.micro = micro
            log(phase="run", mode_name=mode, batch=args.batch, micro=micro)
            med.append(statistics.median(bench(board, args, mode, x)))
            gc.collect()
            torch.cuda.empty_cache()
        log(phase="done", tokens_sec=med, isolation=board.summary())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes", nargs="+", choices=("cuda", "single", "dual", "overlap", "cuda-pipe", "cuda-graph", "graph"),
                   default=["cuda", "single", "dual", "single", "dual", "overlap", "dual"])
    p.add_argument("--source", default="work/prose/train.bin")
    p.add_argument("--trials", type=int, default=7)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--sweep", nargs="+", type=int, help="Fixed overall batch, different overlapping microbatches")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--banks", type=int, default=1)
    p.add_argument("--depth", type=int, default=12)
    main(p.parse_args())
