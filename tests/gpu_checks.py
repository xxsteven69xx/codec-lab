"""Hardware regression suite; run inside the staged Tower container."""
from contextlib import ExitStack
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from codec import local
from digits import log
from gpu_digits import cuda, dirty
from resident import Filter, Matrix
from hevc_templates import PROGRAMS
from train_video_digits import Network, CudaControl
from video_train import Video, VideoSGD
from video_linear import Linear
from templates import ARITHMETIC, FILTERS, wiener


def expect(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"Expected {exc.__name__}")


def matrix():
    n = checks = 0
    for b, k, bits in ((4, 10, 1), (1, 256, 8), (32, 256, 8), (64, 10, 4), (256, 256, 1)):
        with Matrix(b, k, bits) as op:
            x = torch.randint(1<<bits, (b, 256), device="cuda", dtype=torch.uint8)
            w = torch.randint(-4, 5, (k, 256), device="cuda", dtype=torch.int8)
            w[0].fill_(4)
            w[1].fill_(-4)
            x[0].fill_((1<<bits)-1)
            for step in range(4):
                if step == 2:
                    w.neg_()  # Must invalidate the cached weight surface.
                y = op(x, w)
                if not torch.equal(y, x.float() @ w.float().T):
                    raise ArithmeticError("Incorrect extreme-value product")
                n += y.numel()
                x.random_(0, 1<<bits)
            if op.writes != 2:
                raise AssertionError("Wrong surface cache invalidation count")
            expect(ValueError, lambda: op(x.float(), w))
            expect(ValueError, lambda: op(x, w.cpu()))
            expect(ValueError, lambda: op(x, w[:, :-1]))
            expect(ValueError, lambda: op.costs(0))
            with torch.cuda.stream(torch.cuda.Stream()):
                expect(RuntimeError, lambda: op(x, w))
            checks += 5
    for invalid_weight in (True, False):
        op = Matrix(4, 16, 1)
        try:
            x = torch.zeros(4, 256, device="cuda", dtype=torch.uint8)
            w = torch.zeros(16, 256, device="cuda", dtype=torch.int8)
            if invalid_weight:
                w[0, 0] = 5
            else:
                x[0, 0] = 2
            op(x, w)
            expect(ArithmeticError, op.check)
            checks += 1
        finally:
            op.close()
    log(test="layout", outputs=n, invalid_inputs_rejected=checks, errors=0)


def arithmetic():
    with ExitStack() as stack:
        video = Video(stack, verify=True)
        # All 256**3 signed triples, including both endpoints and all ties.
        for i in range(0, 1<<24, 1<<20):
            word = torch.arange(i, i+(1<<20), device="cuda", dtype=torch.int32)
            left, center, right = ((word >> s & 255)-128 for s in (16, 8, 0))
            for flag in (False, True):
                video.mix(left, center, right, inertia=flag)
        video.check()
        log(test="exhaustive_triplets", kernels=2, **video.stats(), errors=int(video.errors.item()))
        z = torch.randint(-127, 128, (3, 37, 19), device="cuda", dtype=torch.int32)
        expected = 2*z
        expected[:, 1:] += z[:, :-1]
        expected[:, 2:] += z[:, :-2]
        assert torch.equal(video.causal(z), (expected+2)//4)
        expected = 2*z
        expected[:, :-1] += z[:, 1:]
        expected[:, :-2] += z[:, 2:]
        assert torch.equal(video.causal(z, True), (expected+2)//4)
        # A one-unit velocity is a fixed point under deterministic rounding.
        # Dither must let the velocity decay even when the loss goes flat.
        p = VideoSGD(video, torch.zeros(4096, device="cuda"))
        p.velocity.fill_(1)
        for _ in range(256):
            p.step(torch.zeros_like(p.w), 1.)
        video.check()
        assert not p.velocity.any().item()
        log(test="temporal_adjoint_and_decay", positions=z.numel(), stuck=0, errors=0)


def hevc():
    for name, (weight, d, offset) in PROGRAMS.items():
        with Filter(local(name+"-256.hevc")) as activation:
            mismatches = torch.zeros((), dtype=torch.int64, device="cuda")
            for j in range(12):
                z = torch.randint(-3072, 3073, (256, 256), device="cuda", dtype=torch.int32)
                if j == 0:
                    z = torch.arange(65536, device="cuda", dtype=torch.int32).view(256, 256)-32768
                if name == "hidden":
                    x, ref = (z+96).clamp(0, 255).byte(), ((3*z+16)//32).clamp(0, 15)
                else:
                    x = z.byte()
                    ref = (((weight*x.int()+(1<<d)//2) >> d)+offset).clamp(0, 255)
                mismatches += torch.count_nonzero(activation(x) != ref)
            log(test="hevc_resident", program=name, pixels=12*65536, errors=int(mismatches))
            assert not int(mismatches)


def dynamic():
    with Filter(local("identity-256-8.ivf")) as av1:
        frames = torch.randint(0, 256, (7, 256, 256), device="cuda", dtype=torch.uint8)
        results = []
        kernels = [*FILTERS.values(), *ARITHMETIC.values()]
        for x, taps in zip(frames, kernels, strict=True):
            av1.configure(taps)
            results.append(av1(x))
        for x, y, taps in zip(frames, results, kernels, strict=True):
            np.testing.assert_array_equal(y.cpu().numpy(), wiener(x.cpu().numpy(), taps))
        log(test="programmable_av1", programs=len(kernels), pixels=frames.numel(), errors=0)


def parallel():
    with ExitStack() as stack:
        m = Linear(Video(stack, True), True)
        outputs = 0
        for n, k, width in ((1, 512, 16), (1, 1536, 512), (1, 8192, 512), (7, 512, 1536),
                            (19, 512, 512), (65, 777, 123), (256, 512, 16), (1, 512, 512)):
            x = torch.randint(-127, 128, (n, width), device="cuda")
            q = torch.randint(-40, 41, (k, width), device="cuda")
            y = m.project(x, m.pack(q.int()), 127*q.sum(1, dtype=torch.int32))
            assert torch.equal(y, x.float() @ q.float().T)
            outputs += y.numel()
        m.check()
        log(test="dual_encoder", outputs=outputs, queues=len(m.streams), errors=0, **m.stats())


def training(hevc):
    with np.load(local("lesson.npz")) as f:
        imgs = cuda(f["images"][:1024])
        labels = cuda(f["labels"][:1024]).long()
    runs = []
    for hw in (True, False):
        with ExitStack() as stack:
            torch.manual_seed(7117)
            net = Network(stack, verify=True, hevc=hevc, control=not hw)
            info = []
            for i, (x, y) in enumerate(zip(imgs.chunk(4), labels.chunk(4), strict=True)):
                if i % 2:
                    x = dirty(x, 1529+i)
                loss = net.train(x, y, 1.2)
                info.append([loss]+[item for p in [net.w1, net.w2] for item in (p.master, p.velocity, p.w)])
            net.v.check()
            if not hw:
                assert isinstance(net.v, CudaControl) and not net.v.count
                for op in (net.w1, net.w2):
                    assert op.video is net.v
            runs.append(info)
    n = 0
    for step, (hardware, software) in enumerate(zip(*runs, strict=True)):
        for field, (actual, expected) in enumerate(zip(hardware, software, strict=True)):
            if not torch.equal(actual, expected):
                bad = int(torch.count_nonzero(actual != expected))
                raise ArithmeticError(f"CUDA-only run disagrees at step {step}, field {field}: {bad} elements")
            n += expected.numel()
    log(test="complete_training_replay", hevc=hevc, steps=4, compared=n, state="loss, master, momentum, projection",
        errors=0)


@torch.no_grad()
def main():
    torch.manual_seed(2018)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    matrix()
    arithmetic()
    hevc()
    dynamic()
    training(False)
    training(True)
    parallel()


if __name__ == "__main__":
    main()
