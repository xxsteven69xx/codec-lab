"""Learn six AV1 Wiener coefficients and a threshold through a frozen NVENC MLP.

Fit the filter with a differentiable CUDA model of AV1's two integer passes.
For deployment, export the taps to an ordinary two-picture AV1 stream and
replace the CUDA model with NVDEC. Verify both the pixels and learned layers.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from codec import local
from digits import Digits, load, log
from gpu_digits import Engine, batches, cuda, dirty
from resident import Av1


def straight(x, hard):
    return hard.detach()+(x-x.detach())


def kernel(half):
    return torch.cat([half, (128-2*half.sum()).view(1), half.flip((0,))])


def frame(x):
    return F.pad(x, (2, 2, 2, 2)).view(-1, 8, 8, 32, 32).transpose(2, 3).reshape(-1, 1, 256, 256)


def unpack(x):
    return x.reshape(-1, 8, 32, 8, 32).transpose(2, 3).reshape(-1, 32, 32)[:, 2:-2, 2:-2]


def av1_model(images, taps):
    """FP32 operations on exact integers. Rounding follows AV1 for 8-bit luma."""
    h = F.conv2d(frame(images.float()), kernel(taps[:3]).view(1, 1, 1, 7), padding=(0, 3))
    h = straight(h/8, torch.floor((h+4)/8)).clamp(-2048, 6143)
    y = F.conv2d(h, kernel(taps[3:]).view(1, 1, 7, 1), padding=(3, 0))
    # Across restoration stripe boundaries, AV1 repeats the second exterior
    # line instead of sampling a third. Frame edges have a zero guard band.
    y[:, :, 55::64] += taps[3]*(h[:, :, 57::64]-h[:, :, 58::64])
    y[:, :, 56::64] += taps[3]*(h[:, :, 54::64]-h[:, :, 53::64])
    z = straight(y/2048, torch.floor((y+1024)/2048)).clamp(0, 255)
    return unpack(z)


class FrozenNetwork(torch.autograd.Function):
    """NVENC integer forward, CUDA straight-through gradient for the input."""
    @staticmethod
    def forward(ctx, features, net):
        logits, first, _ = net.forward(features.byte())
        pre = first.float()*net.s1+net.b1
        ctx.save_for_backward(net.w1, net.w2, (pre > 0) & (pre < 15*net.hs))
        return logits

    @staticmethod
    def backward(ctx, delta):
        w1, w2, mask = ctx.saved_tensors
        return ((delta@w2)*mask)@w1, None


def binary(net, x, threshold, width=10.):
    selected = x.reshape(len(x), -1)[:, net.keep]
    soft = ((selected-threshold+.5)/width).sigmoid()
    return straight(soft, (selected >= threshold).float())


@torch.no_grad()
def evaluate(net, images, labels, taps, threshold, hardware):
    stats = torch.zeros(5, device="cuda", dtype=torch.float64)
    start = time.perf_counter()
    for pos, raw in enumerate(batches(images)):
        y = labels[pos*64:(pos+1)*64]
        predicted = av1_model(raw, taps).byte()
        output = net.filtered(raw) if hardware else predicted
        features = (output.reshape(64, -1)[:, net.keep] >= threshold).byte()
        logits, z, s = net.forward(features)
        gold, a, b = net.forward(features, reference=True)
        stats[0] += torch.count_nonzero(output[:len(y)] != predicted[:len(y)])
        stats[1] += torch.count_nonzero(a != z)+torch.count_nonzero(b != s)
        if net.hevc:
            stats[1] += torch.count_nonzero(net.last_hidden != ((3*a+16)//32).clamp(0, 15))
        stats[2] += torch.count_nonzero(gold != logits)
        stats[3] += (logits[:len(y)].argmax(1) == y).sum()
        stats[4] += F.cross_entropy(logits[:len(y)], y, reduction="sum")
    net.check()
    bad_pixels, bad_dots, bad_logits, correct, ce = stats.tolist()
    if bad_pixels or bad_dots or bad_logits:
        raise ArithmeticError(f"Mismatch: {bad_pixels} pixels, {bad_dots} integer outputs, {bad_logits} logits")
    return dict(n=len(labels), correct=int(correct), accuracy=correct/len(labels), loss=ce/len(labels),
                checked_pixels=len(labels)*784 if hardware else 0, verified_outputs=len(labels)*266,
                checked_hevc=len(labels)*256 if net.hevc else 0,
                seconds=time.perf_counter()-start)


def fit(net, images, y, args):
    # Ranges are the AV1 Wiener bitstream limits, repeated for each axis.
    low = torch.tensor([-5, -23, -17]*2+[70], device="cuda")
    high = torch.tensor([10, 8, 46]*2+[150], device="cuda")
    master = torch.tensor([0., 3., 22., 0., 3., 22., 100.], device="cuda", requires_grad=True)
    opt = torch.optim.Adam([master], lr=.08, fused=True)
    valid, labels = images[55000:], y[55000:]
    test_noise = dirty(valid)
    best = None
    log(model="robust.npz", seed=1217, steps_per_epoch=55000//64, epochs=args.epochs,
        start=master.tolist(), train=55000, validation=5000, learned_parameters=7)
    for ep in range(args.epochs):
        start = time.perf_counter()
        order = torch.randperm(55000, device="cuda")[:55000//64*64].view(-1, 64)
        losses = []
        opt.param_groups[0]["lr"] = .10/(ep+1)**.5
        for j, idx in enumerate(order):
            raw = images[idx]
            if j % 2:
                raw = dirty(raw, seed=31013+ep*9901+j)
            opt.zero_grad(set_to_none=True)
            theta = straight(master, master.round())
            gray = av1_model(raw, theta[:6])
            x = binary(net, gray, theta[6], 12.-min(ep, 6))
            logits = FrozenNetwork.apply(x, net)
            loss = F.cross_entropy(logits, y[idx])
            loss.backward()
            opt.step()
            with torch.no_grad():
                master.clamp_(low, high)
            losses.append(loss.detach())
        net.check()
        theta = master.detach().round()
        taps, threshold = theta[:6], theta[6]
        a = evaluate(net, valid, labels, taps, threshold, False)
        b = evaluate(net, test_noise, labels, taps, threshold, False)
        key = a["loss"]+b["loss"]
        spec = dict(taps=taps.int().tolist(), threshold=int(threshold.item()), model="robust.npz",
                    sha256=hashlib.sha256(local("robust.npz").read_bytes()).hexdigest())
        if best is None or key < best:
            best = key
            args.out.write_text(json.dumps(spec, indent=2)+"\n")
        log(epoch=ep+1, loss=torch.stack(losses).mean().item(), **spec, valid_clean=a["accuracy"],
            valid_noisy=b["accuracy"], validation_loss=key/2, best_loss=best/2,
            seconds=time.perf_counter()-start, nvenc_dots=sum(l.dots for l in net.layers))


def main(args):
    torch.manual_seed(1217)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if args.test and args.fit:
        raise ValueError("Cannot fit on the test split")
    if args.fit and args.model != "robust.npz":
        raise ValueError("Filter fitting uses the frozen robust.npz weights")
    images, labels = load(args.test)
    images = cuda(images.copy())
    labels = cuda(labels.copy()).long()
    with ExitStack() as stack:
        net = Engine(Digits.load(local(args.model)), stack)
        if args.fit:
            fit(net, images, labels, args)
            return
        spec = json.loads(local("learned.json").read_text())
        if hashlib.sha256(local("robust.npz").read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError("Wrong dense weights for the learned filter")
        net.filter = stack.enter_context(Av1(local("learned-256-8.ivf")))
        if not args.test:
            images, labels = images[55000:], labels[55000:]
        taps = torch.tensor(spec["taps"], dtype=torch.float32, device="cuda")
        for tag, raw in [("clean", images), ("noisy", dirty(images))]:
            metrics = evaluate(net, raw, labels, taps, spec["threshold"], True)
            log(split="test" if args.test else "validation", run=tag, **spec, **metrics,
                applied_model=args.model, applied_sha256=hashlib.sha256(local(args.model).read_bytes()).hexdigest(),
                pixel_errors=0, integer_errors=0, logit_errors=0)
        log(nvenc_dots=sum(l.dots for l in net.layers), errors=sum(l.errors.item() for l in net.layers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--model", default="robust.npz", help="Apply the learned filter to this classifier")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("work/learned.json"))
    main(p.parse_args())
