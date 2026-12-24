"""Compare independent, matched work on two NVENC queues, NVDEC and CUDA."""
import argparse
from contextlib import ExitStack
import random
import statistics
import time

import numpy as np
import torch

from benchmark import Board
from codec import local
from digits import log
from resident import Filter, Matrix
from templates import FILTERS, wiener


@torch.no_grad()
def main(args):
    torch.manual_seed(6307)
    torch.set_float32_matmul_precision("highest")
    rng = random.Random(6037)
    with ExitStack() as stack:
        board = Board()
        stack.callback(board.close)
        streams = [torch.cuda.Stream() for _ in range(3)]
        # The default stream feeds the AV1 array copies. NVENC and GEMM each
        # have their own nonblocking CUDA stream and no data dependencies.
        decoder = stack.enter_context(Filter(local("blur-256-8.ivf")))
        frames = torch.randint(0, 256, (16, 256, 256), device="cuda", dtype=torch.uint8)
        inputs = torch.randint(0, 16, (2, 16, 64, 256), device="cuda", dtype=torch.uint8)
        weights = torch.randint(-4, 5, (2, 256, 256), device="cuda", dtype=torch.int8)
        a, b = torch.randn(2, 4096, 4096, device="cuda", dtype=torch.float16)
        out = torch.empty_like(a)
        w = list(weights.unbind())
        enc = []
        for stream in streams[:2]:
            with torch.cuda.stream(stream):
                enc.append(stack.enter_context(Matrix(64, 256, 4, stream=stream)))
        torch.cuda.synchronize()

        def encode(j, i):
            with torch.cuda.stream(streams[j]):
                return enc[j](inputs[j, i%16], w[j])

        def decode(i, count):
            for k in range(count):
                value = decoder(frames[(k+i)%16])
            return value

        def multiply(count):
            with torch.cuda.stream(streams[2]):
                for _ in range(count):
                    torch.mm(a, b, out=out)

        # Changing images, constant weights. Check simultaneous calculation
        # before timing, and check again after all trials finish.
        def verify():
            ys, gray = [], []
            for i in range(16):
                ys.append([encode(0, i), encode(1, i)])
                gray.append(decode(i, 1))
                if not i:
                    multiply(1)
            torch.cuda.synchronize()
            for i in range(16):
                for j in range(2):
                    if not torch.equal(ys[i][j], inputs[j, i].float() @ w[j].float().T):
                        raise ArithmeticError("Concurrent NVENC product changed")
                if not np.array_equal(gray[i].cpu().numpy(), wiener(frames[i].cpu().numpy(), FILTERS["blur"])):
                    raise ArithmeticError("Concurrent AV1 blur changed")
            if not torch.equal(out, a @ b):
                raise ArithmeticError("Concurrent CUDA product changed")
            for op in enc:
                op.check()

        verify()
        log(device=torch.cuda.get_device_name(), names=["enc0", "enc1", "dec", "cuda"],
            matrix=[64, 256, 256], bitplanes=4, blocks_per_encoder=65536,
            av1_frames=args.frames, av1_size=[256, 256], fp16_gemms=args.gemms,
            gemm=[4096, 4096, 4096], trials=args.samples, reps=args.reps,
            protocol="Independent tensors, one process, synchronized trial boundaries. "
                     "Serial runs fence after each engine's work, concurrent runs interleave submissions.")
        jobs = {
            "enc0": (0,), "enc1": (1,), "dec": (2,), "cuda": (3,),
            "both_serial": (0, 1), "both": (0, 1),
            "all_serial": (0, 1, 2, 3), "all": (0, 1, 2, 3),
        }
        samples = {k: [] for k in jobs}
        for trial in range(args.samples+1):
            order = list(jobs)
            rng.shuffle(order)
            for name in order:
                ops = jobs[name]
                sequential = name.endswith("_serial")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for i in range(args.reps if trial else 8):
                    for op in ops:
                        if op <= 1:
                            encode(op, i)
                        elif op == 2:
                            decode(i, args.frames)
                        else:
                            multiply(args.gemms)
                        if sequential:
                            torch.cuda.synchronize()
                torch.cuda.synchronize()
                if trial:
                    samples[name].append((time.perf_counter()-t0)*1000/args.reps)
        verify()
        med = {k: statistics.median(v) for k, v in samples.items()}
        for name in jobs:
            log(suite="overlap", label=name, median_ms=med[name], samples_ms=samples[name])
        log(dual_gain=med["both_serial"]/med["both"], concurrent_gain=med["all_serial"]/med["all"],
            dual_vs_sum=(med["enc0"]+med["enc1"])/med["both"],
            all_vs_sum=sum(med[n] for n in ("enc0", "enc1", "dec", "cuda"))/med["all"],
            dual_blocks_sec=131072000/med["both"], checked_nvenc=2*16*64*256*2,
            checked_pixels=2*16*256*256, checked_fp16=2*4096**2, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--reps", type=int, default=56)
    p.add_argument("--frames", type=int, default=80)
    p.add_argument("--gemms", type=int, default=2)
    a = p.parse_args()
    if min(a.samples, a.reps, a.frames, a.gemms) < 1:
        p.error("Trial and work counts must be positive.")
    main(a)
