"""Matched, synchronized benchmarks. Run inside the same container for all CPUs/GPUs."""
import argparse
import ctypes as ct
from contextlib import ExitStack
import json
import os
import platform
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

from codec import local
from digits import Digits, KEEP, load
from gpu_digits import Engine, cuda
from language import Transformer, log
from resident import Av1, Matrix
from templates import FILTERS, wiener


class Board:
    """NVML millijoule counter, covering the entire board, including other work."""
    def __init__(self):
        self.handle = ct.c_void_p()
        self.lib = None
        try:
            lib = ct.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() == 0 and lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.handle)) == 0:
                self.lib = lib
        except (AttributeError, OSError):
            pass

    def energy(self):
        result = ct.c_ulonglong()
        if self.lib and self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ct.byref(result)) == 0:
            return result.value
        return None

    def utilization(self):
        out = {}
        if self.lib:
            for engine in ["Encoder", "Decoder"]:
                fn = getattr(self.lib, "nvmlDeviceGet"+engine+"Utilization")
                pct, window = ct.c_uint(), ct.c_uint()
                if fn(self.handle, ct.byref(pct), ct.byref(window)) == 0:
                    out[engine.lower()+"_pct"] = pct.value
        return out

    def close(self):
        if self.lib:
            self.lib.nvmlShutdown()


def timed(fn, n, gpu):
    """Wall time includes host command submission and the final GPU wait."""
    if gpu:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(n):
        fn(i)
    if gpu:
        torch.cuda.synchronize()
    return time.perf_counter()-start


def measure(args, board, suite, label, fn, items, gpu, **extra):
    warm = 3 if suite == "generation" else 16
    timed(fn, warm, gpu)
    single = [timed(fn, 1, gpu)*1000 for _ in range(args.samples)]
    pilot = timed(fn, warm, gpu)/warm
    reps = max(1, min(20000, round(args.seconds/args.samples/max(1e-6, pilot))))
    ms = []
    initial = board.energy() if gpu else None
    t = time.perf_counter()
    util = []
    for _ in range(args.samples):
        ms.append(1e3*timed(fn, reps, gpu)/reps)
        if gpu:
            util.append(board.utilization())
    elapsed = time.perf_counter()-t
    final = board.energy() if gpu else None
    watts = joules = None
    if initial is not None and final is not None and final > initial:
        joules = (final-initial)/1000
        watts = joules/elapsed
    median = statistics.median(ms)
    total = reps*args.samples*items
    log(suite=suite, label=label, batch=items, per_trial=reps, warmup=warm, trials=len(ms),
        median_ms=median, sync_latency_ms=statistics.median(single), samples_ms=ms,
        p10_ms=float(np.percentile(ms, 10)), p90_ms=float(np.percentile(ms, 90)),
        items_sec=1e3*items/median, board_J=joules, seconds=elapsed, board_W=watts,
        board_mJ_item=1000*joules/total if joules else None,
        **{k: statistics.median(a[k] for a in util if k in a) for k in (util[0] if util else {})}, **extra)


def arrays():
    raw, _ = load()
    return raw[55000:55000+16*64].copy().reshape(16, 64, 28, 28)


class Graph:
    """Replay a warmed CUDA graph, including a device copy to its static input."""
    def __init__(self, fn, x):
        self.x = x.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(self.x)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.y = fn(self.x)

    def __call__(self, x):
        self.x.copy_(x)
        self.graph.replay()
        return self.y


def classification(args, board):
    raw = arrays()
    weights = Digits.load(local("mnist.npz"))
    w1, w2 = weights.q1.astype(np.float32), weights.q2.astype(np.float32)
    def cpu(i):
        x = (raw[i%16].reshape(64, 784)[:, KEEP] >= 100).astype(np.float32)
        h = np.rint(((x@w1.T)*weights.s1+weights.b1)/weights.hs).clip(0, 15)
        return (h@w2.T)*(weights.hs*weights.s2)+weights.b2
    with ExitStack() as stack:
        net = Engine(weights, stack)
        images = list(cuda(raw).unbind(0))
        f1, f2 = net.q1.float().T, net.q2.float().T
        i1, i2 = net.q1.T, F.pad(net.q2, (0, 0, 0, 6)).T
        def fp(x):
            x = net.features(x).float()
            h = (((x@f1)*net.s1+net.b1)/net.hs).round().clamp(0, 15)
            return (h@f2)*(net.hs*net.s2)+net.b2
        def integer(x):
            x = net.features(x).to(torch.int8)
            a = torch._int_mm(x, i1)
            h = ((a.float()*net.s1+net.b1)/net.hs).round().clamp(0, 15).to(torch.int8)
            return torch._int_mm(h, i2)[:, :10].float()*(net.hs*net.s2)+net.b2
        def video(x):
            return net.forward(net.features(x))[0]
        functions = [("CUDA FP32", fp), ("CUDA INT8", integer),
                     ("CUDA graph INT8", Graph(integer, images[0])), ("NVENC + CUDA", video)]
        for i, x in enumerate(images):
            reference = cuda(cpu(i))
            for label, fn in functions:
                if not torch.equal(fn(x), reference):
                    raise ArithmeticError("Classifier mismatch: "+label)
        net.check()
        log(check="digits", batches=16, images=1024, exact_logits=10240,
            backends=["NumPy"]+[name for name, _ in functions], errors=0)
        measure(args, board, "digits", "NumPy", cpu, 64, False, filter="none", transfer=False)
        for label, fn in functions:
            measure(args, board, "digits", label, lambda i: fn(images[i%16]), 64, True,
                    filter="none", transfer=False)
        # Host-visible comparison: upload 50,176 image bytes and read 2,560 score bytes per call.
        pinned = torch.from_numpy(raw).pin_memory()
        x = torch.empty_like(images[0])
        out = torch.empty((64, 10), dtype=torch.float32, pin_memory=True)
        for label, fn in functions:
            def transfer(i):
                x.copy_(pinned[i%16], non_blocking=True)
                out.copy_(fn(x), non_blocking=True)
            measure(args, board, "transfer", label, transfer, 64, True, filter="none", transfer=True,
                    upload_bytes=50176, download_bytes=2560)
        # Compare the full robust path to an independent CUDA implementation.
        net.filter = stack.enter_context(Av1(local("blur-256-8.ivf")))
        taps = cuda(np.array([1, 4, 6, 4, 1], np.float32))
        kernel = (taps[:, None]*taps[None, :]).view(1, 1, 5, 5)
        def conv(x):
            v = F.conv2d(x[:, None].float(), kernel, padding=2)
            return ((v[:, 0]+128)/256).floor().byte()
        for img in images:
            if not torch.equal(conv(img), net.filtered(img)):
                raise ArithmeticError("Filtered pixels differ")
        log(check="digits_blur", pixels=1024*28*28, errors=0)
        graph = Graph(lambda x: integer(conv(x)), images[0])
        for x in images:
            if not torch.equal(graph(x), video(net.filtered(x))):
                raise ArithmeticError("Graph and video scores differ")
        for label, fn in [("CUDA conv + INT8", lambda x: integer(conv(x))),
                          ("CUDA graph INT8", graph),
                          ("NVDEC + CUDA INT8", lambda x: integer(net.filtered(x))),
                          ("NVDEC + NVENC + CUDA", lambda x: video(net.filtered(x)))]:
            measure(args, board, "digits", label, lambda i: fn(images[i%16]), 64, True,
                    filter="blur", transfer=False)
        net.check()


def filters(args, board):
    rng = np.random.default_rng(2207)
    raw = rng.integers(0, 256, (16, 256, 256), np.uint8)
    frames = list(cuda(raw).unbind(0))
    taps = cuda(np.array([1, 4, 6, 4, 1], np.float32))
    kernel = (taps[:, None]*taps[None, :]).view(1, 1, 5, 5)
    def cpu(i):
        return wiener(raw[i%16], FILTERS["blur"])
    def conv(i):
        x = F.pad(frames[i%16][None, None].float(), (2, 2, 2, 2), mode="replicate")
        y = F.conv2d(x, kernel)[0, 0]
        return ((y+128)/256).floor().byte()
    with Av1(local("blur-256-8.ivf")) as av1:
        for i in range(16):
            gold = cuda(cpu(i))
            if not torch.equal(conv(i), gold) or not torch.equal(av1(frames[i]), gold):
                raise ArithmeticError("Blur implementations differ")
        log(check="blur", pixels=16*256*256, errors=0)
        def fixed(x):
            x = F.pad(x[None, None].float(), (2, 2, 2, 2), mode="replicate")
            return ((F.conv2d(x, kernel)[0, 0]+128)/256).floor().byte()
        graph = Graph(fixed, frames[0])
        for i, f in enumerate(frames):
            if not torch.equal(graph(f), conv(i)):
                raise ArithmeticError("Graph filter differs")
        for label, fn, gpu in [("NumPy", cpu, False), ("CUDA conv", conv, True),
                               ("CUDA graph", lambda i: graph(frames[i%16]), True),
                               ("NVDEC", lambda i: av1(frames[i%16]), True)]:
            measure(args, board, "blur_frame", label, fn, 1, gpu, pixels=256*256)


def matrices(args, board):
    torch.manual_seed(10145)
    for b, k, bits in [(1, 128, 4), (64, 256, 1), (64, 256, 4)]:
        x = torch.randint(1<<bits, (b, 256), dtype=torch.uint8, device="cuda")
        w = torch.randint(-4, 5, (k, 256), dtype=torch.int8, device="cuda")
        with Matrix(b, k, bits) as op:
            expected = x.float() @ w.float().T
            if not torch.equal(op(x, w), expected):
                raise ArithmeticError("Matrix mismatch")
            for label, fn in [("CUDA FP32", lambda i: x.float() @ w.float().T),
                              ("NVENC", lambda i: op(x, w))]:
                measure(args, board, "matrix", label, fn, b*k, True,
                        rows=b, columns=k, bits=bits, block_dots=b*k*bits)
            op.check()


def generation(args, board):
    from reference import Text
    req = dict(prompt="the stranger said, ", length=64, temperature=0, seed=1729)
    path = local("textnet.npz")
    cpu = Text(path)
    out = cpu.generate(req)["sample"]
    measure(args, board, "generation", "NumPy", lambda i: cpu.generate(req), 64, False)
    for name, label in [("cuda", "CUDA FP32"), ("nvenc", "NVENC + CUDA")]:
        with Transformer(path, name) as model:
            def run(i):
                from language import text
                return text(model.generate(**req))
            if run(0) != out:
                raise ArithmeticError("Greedy samples differ")
            measure(args, board, "generation", label, run, 64, True)
    log(check="generation", greedy_characters=64, errors=0, prompt=req["prompt"], continuation=out)


@torch.no_grad()
def main(args):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    board = Board()
    log(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        numpy=np.__version__, threads=os.environ.get("OPENBLAS_NUM_THREADS"), cpu=platform.machine(),
        energy="NVML cumulative whole-board mJ" if board.energy() is not None else "unavailable",
        mode="warm, wall time, synchronized trial boundaries", data="MNIST validation")
    try:
        for suite in args.suites:
            {"digits": classification, "filter": filters, "matrix": matrices, "text": generation}[suite](args, board)
    finally:
        board.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--seconds", type=float, default=2.0, help="Minimum target duration per backend")
    p.add_argument("--suites", nargs="+", choices=("digits", "filter", "matrix", "text"),
                   default=["digits", "filter", "matrix", "text"])
    main(p.parse_args())
