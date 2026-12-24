"""Characterize the compute, memory, decoder and dual-encoder rates on Tower."""
import argparse
from contextlib import ExitStack
import statistics
import time

import torch

from board_guard import Isolated
from codec import local
from novel import log
from resident import Matrix, Filter


def measure(b, name, fn, count, trials, work, unit):
    for j in range(min(count, 16)):
        fn(j)
    torch.cuda.synchronize()
    rates, clocks = [], []
    for trial in range(trials):
        start = time.perf_counter()
        for j in range(count):
            fn(j)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        rates.append(count*work/elapsed)
        clocks.append(b.check())
    rate = statistics.median(rates)
    log(test=name, unit=unit, rates=rates, median=rate, count=count, trials=trials,
        gpu_MHz=[r["gpu_MHz"] for r in clocks], video_MHz=[r["video_MHz"] for r in clocks],
        memory_MHz=[r["memory_MHz"] for r in clocks], encoder_pct=[r.get("encoder_pct") for r in clocks],
        decoder_pct=[r.get("decoder_pct") for r in clocks])
    return rate


@torch.no_grad()
def main(trials):
    torch.manual_seed(53)
    torch.set_float32_matmul_precision("highest")
    with ExitStack() as stack:
        b = stack.enter_context(Isolated())
        log(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
            before=b.check())
        n = 256*2**20
        x = torch.randint(256, (n,), device="cuda", dtype=torch.uint8)
        y = torch.empty_like(x)
        bw = measure(b, "D2D_256MiB", lambda i: y.copy_(x), 128, trials, 2*n*1e-9, "GB/s")
        if not torch.equal(x, y):
            raise ArithmeticError("Device copy changed data")
        del x, y
        peaks = []
        for size in (4096, 8192):
            x, y = torch.randn((2, size, size), device="cuda", dtype=torch.bfloat16).unbind()
            z = torch.empty_like(x)
            peaks.append(measure(b, "BF16_"+str(size), lambda i: torch.mm(x, y, out=z),
                                 72 if size == 4096 else 12, trials, 2*size**3*1e-12, "TFLOP/s"))
            if not torch.isfinite(z).all():
                raise ArithmeticError("Nonfinite CUDA output")
            del x, y, z
        dec = stack.enter_context(Filter(local("quarter-256-8.ivf")))
        frames = torch.randint(256, (16, 256, 256), device="cuda", dtype=torch.uint8).unbind()
        fps = measure(b, "AV1_triplets", lambda i: dec(frames[i%16]), 2048, trials, 1, "frames/s")
        for f in frames:
            z = f.int()[:, :255].view(256, 85, 3)
            ref = (z[:, :, 0]+2*z[:, :, 1]+z[:, :, 2]+2)//4
            if not torch.equal(dec(f)[:, 1:255:3], ref):
                raise ArithmeticError("AV1 arithmetic changed")
        # Eight bitplanes. No repeated weights on adjacent frames.
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        inputs = torch.randint(256, (2, 16, 32, 256), device="cuda", dtype=torch.uint8)
        weights = torch.randint(-4, 5, (2, 16, 256, 256), device="cuda", dtype=torch.int8)
        engines = []
        for stream in streams:
            with torch.cuda.stream(stream):
                engines.append(stack.enter_context(Matrix(32, 256, 8, stream=stream)))
        torch.cuda.synchronize()

        def both(i, check=False):
            for j, stream in enumerate(streams):
                with torch.cuda.stream(stream):
                    x, w = inputs[j, i%16], weights[j, i%16]
                    y = engines[j](x, w)
                    if check and not torch.equal(y, x.float() @ w.float().T):
                        raise ArithmeticError("Encoder changed an integer")
        mb = measure(b, "NVENC_2x4096", both, 56, trials, 2*65536, "blocks/s")
        for i in range(16):
            both(i, True)
        for op in engines:
            op.check()
        n = 35659776
        at = 256
        log(reference="35.8M", position=at, bytes_per_KV_position=49152,
            ideal_FP32_stream_tokens_sec=bw*1e9/(4*n+49152*at),
            BF16_prefill_tokens_sec=.5*max(peaks)*1e12/(2*n+4*12*512*(at+1)/2),
            ideal_video_tokens_sec=mb/(546*256*8*2+64),
            grouped_six_video_tokens_sec=mb/(576*256*8*2+64),
            triplets_sec=fps*256*85, checked_pixels=16*256*85,
            checked_integers=16*2*32*256, errors=0, isolation=b.summary())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=9)
    main(p.parse_args().trials)
