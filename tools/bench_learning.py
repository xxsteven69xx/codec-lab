"""Time the same three-codec classifier on NumPy, CUDA and the video engines."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

from benchmark import Board, Graph, arrays, measure
from codec import local
from digits import Digits, KEEP, log
from gpu_digits import Engine, cuda
from learned import av1_model
from resident import Filter
from templates import wiener
from train_video_digits import Network


def inference(args, board):
    net = Digits.load(local("tricodec.npz"))
    spec = json.loads(local("learned.json").read_text())
    data = arrays()
    raw = list(cuda(data).unbind())
    taps = cuda(spec["taps"]).float()
    threshold = spec["threshold"]
    def cpu(i):
        frames = np.pad(data[i%16], ((0, 0), (2, 2), (2, 2))).reshape(8, 8, 32, 32)
        y = wiener(frames.transpose(0, 2, 1, 3).reshape(256, 256), spec["taps"])
        x = y.reshape(8, 32, 8, 32).transpose(0, 2, 1, 3).reshape(64, 32, 32)[:, 2:-2, 2:-2]
        features = (x.reshape(64, 784)[:, KEEP] >= threshold).astype(np.float32)
        return net.forward(features)[0]
    expected = [cuda(cpu(i)) for i in range(16)]
    measure(args, board, "three_codecs", "NumPy", cpu, 64, False)
    keep = cuda(KEEP)
    q1 = cuda(net.q1).T
    q2 = F.pad(cuda(net.q2), (0, 0, 0, 6)).T
    def integer(x):
        a = av1_model(x, taps).reshape(64, 784)
        u = (a[:, keep] >= threshold).to(torch.int8)
        h = ((3*torch._int_mm(u, q1)+16)//32).clamp(0, 15).to(torch.int8)
        return torch._int_mm(h, q2)[:, :10].float()*(net.hs*net.s2)
    def test(name, fn):
        for x, y in zip(raw, expected, strict=True):
            if not torch.equal(fn(x), y):
                raise ArithmeticError("Incorrect scores for "+name)
        log(check="three_codecs", label=name, exact_logits=10240, errors=0)
        measure(args, board, "three_codecs", name, lambda i: fn(raw[i%16]), 64, True)
    test("CUDA INT8", integer)
    test("CUDA graph INT8", Graph(integer, raw[0]))
    for dual in (False, True):
        with ExitStack() as stack:
            m = Engine(net, stack, threshold=threshold, parallel=dual)
            m.filter = stack.enter_context(Filter(local("learned-256-8.ivf")))
            def video(x):
                return m.forward(m.preprocess(x))[0]
            test("AV1 / H.264 / HEVC"+(" (dual)" if dual else " (serial)"), video)
            m.check()


def training(args, board):
    # Load the same 32 batches for both implementations. No validation,
    # checkpoint writes, verification products or host transfers in the timer.
    with np.load(local("lesson.npz"), allow_pickle=False) as f:
        images = cuda(f["images"][:8192]).view(32, 256, 28, 28).unbind(0)
        labels = cuda(f["labels"][:8192]).long().view(32, 256).unbind(0)
    digests = []
    for control in (True, False):
        with ExitStack() as stack:
            torch.manual_seed(2242)
            m = Network(stack, verify=False, hevc=True, control=control)
            def run(n):
                for j in range(n):
                    m.train(images[j%32], labels[j%32], 1.2)
                torch.cuda.synchronize()
            run(4)
            energy = board.energy()
            times = []
            for _ in range(args.samples):
                start = time.perf_counter()
                run(args.steps)
                times.append((time.perf_counter()-start)*1e3/args.steps)
            end = board.energy()
            m.v.check()
            # Compare optimizer state as well as the rounded matrices.
            state = hashlib.sha256()
            for layer in (m.w1, m.w2):
                for param in (layer.w, layer.master, layer.velocity):
                    state.update(param.cpu().numpy().tobytes())
            digests.append(state.hexdigest())
            median = statistics.median(times)
            log(suite="train_step", label="CUDA FP32" if control else "AV1 / H.264 / HEVC",
                warmup=4, trials=args.samples, per_trial=args.steps, batch=256,
                median_ms=median, samples_ms=times, items_sec=256000/median, verify=False,
                board_mJ_step=(end-energy)/(args.samples*args.steps) if end and energy else None,
                sha256=state.hexdigest(), **m.v.count)
    if digests[0] != digests[1]:
        raise ArithmeticError("Trained state differs between timed executions")
    log(check="train_step", steps=4+args.steps*args.samples, errors=0, sha256=digests[0])


@torch.no_grad()
def main(args):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    b = Board()
    try:
        log(device=torch.cuda.get_device_name(), torch=torch.__version__, numpy=np.__version__,
            inference="1024 validation digits; learned AV1, threshold 107, HEVC activation",
            training="Random weights; same seed, dropout and stochastic rounding. Batch already resident.",
            timing="Synchronized trials, warm wall clock; energy includes board idle and other clients.")
        inference(args, b)
        training(args, b)
    finally:
        b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--seconds", type=float, default=2.)
    p.add_argument("--steps", type=int, default=16)
    args = p.parse_args()
    if min(args.samples, args.steps, args.seconds) <= 0:
        p.error("Use positive sample counts, steps and seconds")
    main(args)
