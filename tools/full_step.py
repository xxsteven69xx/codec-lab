"""A complete quantized fine-tuning step through all transformer projections.

The long pretraining run uses CUDA for the transformer body. Here we deliberately
pay the much higher cost of routing every dense projection, its input derivative
and its weight gradient through H.264 ME. AV1 applies momentum and weight updates.
Layer normalization, attention, GELU, cross-entropy and their VJPs use CUDA.
Input lookup, positions and layer norm scales are held fixed. An independent
output-head overlay keeps input embeddings fixed even though pretraining ties them.
"""
import argparse
from contextlib import ExitStack
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from codec import local
from novel import WINDOW, log, restore, software_stem
from video_linear import Linear, quantize
from video_train import Video, VideoSGD


class Products:
    """FP32 reference is summed in slices so even the 8,192-wide VJP is exact."""
    def __init__(self, video, reference_only=False, parallel=True, native=False):
        self.engine = Linear(video, parallel=parallel and not reference_only, native=native)
        self.reference_only = reference_only
        self.errors = torch.zeros((), device="cuda", dtype=torch.int64)
        self.counts = {}

    def __call__(self, x, w, phase):
        if x.ndim != 2 or w.ndim != 2 or x.size(1) != w.size(1):
            raise ValueError("Inconsistent matrix product")
        with torch.no_grad():
            check = 0
            for a, b in zip(x.split(1024, 1), w.split(1024, 1), strict=True):
                # 127 * 40 * 1,024 < 2**24; last addition is in int32.
                check = check+(a.float() @ b.float().T).int()
            if self.reference_only:
                return check
            before = sum(op.dots for op in self.engine.ops.values())
            offsets = 127*w.sum(1, dtype=torch.int32)
            result = self.engine.project(x, self.engine.pack(w.int()), offsets)
            n = sum(op.dots for op in self.engine.ops.values())-before
            self.errors += torch.count_nonzero(result != check)
            for k, value in [(phase+"_blocks", n), (phase+"_products", 1),
                             (phase+"_integers", result.numel())]:
                self.counts[k] = self.counts.get(k, 0)+value
            return result

    def check(self):
        self.engine.check()
        if self.errors.item():
            raise ArithmeticError("NVENC and CUDA projection results disagree")


class Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, layer, products):
        a, sx = quantize(x.flatten(0, 1), 127)
        q = layer.opt.w
        out = products(a, q, "forward")
        ctx.layer, ctx.products = layer, products
        ctx.shape = x.shape
        ctx.save_for_backward(a*sx[:, None], q)
        return (out.float()*sx[:, None]*layer.sw).view(*x.shape[:-1], len(q))

    @staticmethod
    def backward(ctx, dy):
        # An integer straight-through estimator. Re-quantize the derivative
        # per row for dX, and per feature for dW. Quantization noise is real;
        # verification checks exact equality with this estimator, not FP32 SGD.
        x, w = ctx.saved_tensors
        layer, products = ctx.layer, ctx.products
        d = dy.flatten(0, 1)
        e, se = quantize(d*layer.sw, 127)
        dx = products(e, w.T, "backward").float()*se[:, None]
        u, su = quantize(d.T, 127)
        v, sv = quantize(x.T, 40)
        grad = products(u, v, "gradient").float()*su[:, None]*sv
        if layer.grad is not None:
            raise RuntimeError("Projection unexpectedly shared")
        layer.grad = grad
        return dx.view(ctx.shape), None, None


class Layer:
    def __init__(self, name, weight, video):
        self.name = name
        w, self.sw = quantize(weight)
        self.opt = VideoSGD(video, w, factor=1, bound=40)
        self.grad = None


class Trainer:
    def __init__(self, model, stem, video, reference_only, parallel=True, native=False):
        self.model = model.requires_grad_(False).eval()
        self.stem = stem
        banks = getattr(stem, "banks", 1)
        stem.opt = VideoSGD(video, stem.w.float(), groups=banks)
        self.layers = {id(w): Layer(name, w, video) for name, w in model.named_parameters()
                       if name.endswith(".weight") and w.ndim == 2}
        if len(self.layers) != 4*len(model.blocks)+banks+1:
            raise ValueError("Unexpected dense projection count")
        self.video = video
        self.mul = Products(video, reference_only, parallel, native)

    def __call__(self, x, weight):
        return Project.apply(x, self.layers[id(weight)], self.mul)

    @torch.no_grad()
    def software(self, x, y):
        reference = Linear()
        reference.overrides = {key: layer.opt.w for key, layer in self.layers.items()}
        bits = self.model.codes(x)
        h = (self.stem.reference().forward(bits) if hasattr(self.stem, "reference")
             else software_stem(bits, self.stem.w))
        z = self.model(x, h, proj=reference, head=reference)
        return F.cross_entropy(z.flatten(0, 1), y.flatten()).item(), z

    def train(self, x, y, rate):
        bits = self.model.codes(x)
        if hasattr(self.stem, "gradient"):
            features, gate = self.stem.forward(bits, save=True)
        else:
            features, gate = self.stem.forward(bits), None
        features.requires_grad_()
        logits = self.model(x, features, proj=self, head=self)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        reference_loss, target = self.software(x, y)
        if not torch.equal(logits, target) or not math.isfinite(reference_loss):
            raise ArithmeticError("Quantized forward pass does not reproduce CUDA logits")
        loss.backward()
        self.mul.check()
        changed = []
        for layer in self.layers.values():
            if layer.grad is None:
                raise ArithmeticError("Missing matrix gradient")
            old = layer.opt.w
            # Optimize in quantization units. Normalize the layer's derivative
            # before VideoSGD to avoid losing small downstream gradients.
            grad = layer.grad*layer.sw[:, None]
            layer.opt.step(grad/grad.square().mean().sqrt().clamp_min(1e-20), rate)
            changed.append(torch.count_nonzero(old != layer.opt.w))
            layer.grad = None
        if gate is not None:
            self.stem.update(self.stem.gradient(bits, features.grad, gate), rate)
        else:
            self.stem.backward_and_step(bits, features.grad, rate)
        self.video.check()
        changes = torch.stack(changed)
        return dict(loss_before=reference_loss, logits_checked=logits.numel(),
                    changed=int(changes.sum()), changed_layers=int((changes != 0).sum()))

    def export(self, path, base):
        params = {layer.name: (layer.opt.master-layer.opt.initial).to(torch.int8).cpu().numpy()
                  for layer in self.layers.values()}
        params.update(base=hashlib.sha256(base.read_bytes()).hexdigest(), stem=self.stem.w.cpu().numpy())
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **params)
        tmp.replace(path)


def tokens(data, split, offset, n):
    # Read only the requested prefix of our own prepared training/validation
    # files. Do not transfer the source passage into the logs or overlay.
    a = np.fromfile(data/(split+".bin"), count=n+1, offset=2*offset, dtype="<i2")
    if len(a) != n+1 or int(a.min()) < 0 or int(a.max()) >= 8192:
        raise ValueError("Invalid token slice")
    v = torch.tensor(a, device="cuda", dtype=torch.long)[None]
    return v[:, :-1], v[:, 1:]


def main(args):
    if not 1 <= args.tokens <= 512 or args.steps < 1 or args.offset < 0 or args.lr <= 0:
        raise ValueError("Use a positive number of steps and up to one window")
    torch.manual_seed(7771)
    torch.set_float32_matmul_precision("highest")
    if args.budget:
        mem = torch.cuda.get_device_properties(0).total_memory
        if torch.cuda.mem_get_info()[0] < (args.budget+2048)*2**20:
            raise RuntimeError("Insufficient headroom for a concurrent video step")
        torch.cuda.set_per_process_memory_fraction(args.budget*2**20/mem)
    train = "train" if (args.data/"train.bin").is_file() else "train-00"
    x, y = tokens(args.data, train, args.offset, args.tokens)
    valid = tokens(args.data, "val", 1025, 256)
    base = local(args.model)
    with ExitStack() as stack:
        from board_guard import Isolated
        board = Isolated(exclusive=args.isolated)
        if args.isolated:
            stack.enter_context(board)
        else:
            stack.callback(board.close)
        before = board.check()
        with np.load(base, allow_pickle=False) as f:
            arch = str(f["arch"]) if "arch" in f else "novel"
        loader, engine = restore, Video
        if arch == "folio":
            from folio import restore as loader
            from folio_video import Pair as engine
        video = engine(stack, True)
        model, stem = loader(base, local(args.vocab), video)
        if args.tokens > model.window:
            raise ValueError("Step exceeds this model's context")
        trainer = Trainer(model, stem, video, args.control, not args.serial, args.native)
        log(base=hashlib.sha256(base.read_bytes()).hexdigest(), tokens=args.tokens, offset=args.offset,
            training_file=train+".bin", data=str(args.data),
            projections=len(trainer.layers), projection_weights=sum(l.opt.w.numel() for l in trainer.layers.values()),
            seed=7771, lr=args.lr, steps=args.steps, control=args.control,
            dual_projection_queues=trainer.mul.engine.parallel, native=args.native, architecture=arch,
            sequential=args.sequential, isolated=args.isolated, start=before,
            validation_before=trainer.software(*valid)[0])
        for i in range(args.steps):
            if args.sequential and i:
                x, y = tokens(args.data, train, args.offset+i*args.tokens, args.tokens)
            torch.cuda.synchronize()
            start = time.perf_counter()
            stats = trainer.train(x, y, args.lr)
            torch.cuda.synchronize()
            step_seconds = time.perf_counter()-start
            after, _ = trainer.software(x, y)
            val_after, _ = trainer.software(*valid)
            if not math.isfinite(after+val_after):
                raise ArithmeticError("Diverged")
            log(step=i+1, seconds=time.perf_counter()-start, step_seconds=step_seconds,
                board=board.check(), loss_after=after,
                validation_after=val_after, **stats, **trainer.mul.counts, **video.stats(),
                projection_submissions=trainer.mul.engine.stats()["linear_submissions"],
                video_errors=int(video.errors.item()), projection_errors=int(trainer.mul.errors.item()),
                peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        if args.out:
            trainer.export(args.out, base)
            log(overlay=args.out.name, sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
                isolation=board.summary())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("work/prose"))
    p.add_argument("--model", default="novel.npz")
    p.add_argument("--vocab", default="prose.model")
    p.add_argument("--out", type=Path)
    p.add_argument("--offset", type=int, default=20000)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--sequential", action="store_true", help="Advance along the training book after each update")
    p.add_argument("--native", action="store_true", help="Use the paired native queue submission")
    p.add_argument("--isolated", action="store_true", help="Require an uncontended GPU for timing")
    p.add_argument("--budget", type=int, help="Optional limit on PyTorch allocations, MiB")
    p.add_argument("--lr", type=float, default=.35)
    p.add_argument("--serial", action="store_true", help="Use one NVENC queue for both weight digits")
    p.add_argument("--control", action="store_true",
                    help="Use CUDA for dense products; retain video features and AV1 optimization")
    main(p.parse_args())
