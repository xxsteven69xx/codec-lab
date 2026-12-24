"""From random initialization to learned digits with both codecs in the optimizer."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
import numpy as np
import torch
from codec import local
from digits import KEEP, load, log
from gpu_digits import cuda, dirty
from learned import av1_model, frame, unpack
from resident import Av1, Filter
from video_train import Video, VideoSGD


class CudaControl:
    """Deliberately selected software control. Never opens a codec session."""
    def __init__(self):
        self.count = {}
        self.verify = False
        self.errors = torch.zeros((), device="cuda", dtype=torch.int64)

    def mm(self, x, w, *args):
        return (x.float() @ w.float().T).int()

    def mix(self, left, center, right, phase, inertia=False):
        # Match the decoder's contiguous output before rand_like consumes a
        # random stream. The classification gradient is a transposed view.
        if inertia:
            return ((left+14*center+right+8)//16).contiguous()
        return ((left+2*center+right+2)//4).contiguous()

    def check(self):
        pass


class Network:
    def __init__(self, stack, verify, stochastic=True, hevc=False, *, control=False):
        self.control = control
        self.v = CudaControl() if control else Video(stack, verify)
        self.stochastic = stochastic
        spec = json.loads(local("learned.json").read_text())
        self.hevc = hevc
        if control:
            self.taps = cuda(spec["taps"]).float()
        else:
            self.filter = stack.enter_context(Av1(local("learned-256-8.ivf")))
            self.activation = stack.enter_context(Filter(local("hidden-256.hevc"))) if hevc else None
        self.threshold = spec["threshold"]
        self.keep = cuda(KEEP)
        self.w1 = VideoSGD(self.v, torch.randn(256, 768, device="cuda")*1.6, stochastic)
        self.w2 = VideoSGD(self.v, torch.randn(10, 256, device="cuda")*1.1, stochastic)
        self.s1, self.s2, self.hs = .055, .072, .57
        if self.hevc:
            self.s1 = (3/32)*self.hs

    def inputs(self, images):
        if self.control:
            y = av1_model(images, self.taps)
            return (y.reshape(len(images), 784)[:, self.keep] >= self.threshold).byte()
        f = frame(images)
        filtered = unpack(torch.stack([self.filter(x[0]) for x in f.unbind()]))
        self.v.add("nvdec_feature_pixels", images.numel())
        return (filtered.reshape(len(images), 784)[:, self.keep] >= self.threshold).byte()

    def forward(self, x, train):
        v = self.v
        z = sum(v.mm(a, b) for a, b in zip(x.split(256, 1), self.w1.w.split(256, 1)))
        if self.hevc and self.control:
            h = ((3*z+16)//32).clamp(0, 15).byte()
        elif self.hevc:
            h = self.activation((z+96).clamp(0, 255).byte())
            self.v.add("nvdec_hidden_values", h.numel())
            if self.v.verify:
                self.v.errors += torch.count_nonzero(h != ((3*z+16)//32).clamp(0, 15))
                self.v.add("checked_hevc_values", h.numel())
        else:
            h = (z.float()*self.s1/self.hs).round().clamp(0, 15).byte()
        mask = (torch.rand(h.shape, device="cuda") > .15) if train else 1
        h = h*mask
        logits = v.mm(h, self.w2.w, 4).float()*(self.hs*self.s2/(.85 if train else 1))
        gate = 3*z < 15*32 if self.hevc else z*self.s1 < 15*self.hs
        return logits, h, (z > 0) & gate & mask

    def train(self, imgs, labels, lr):
        x = self.inputs(imgs)
        y, h, gate = self.forward(x, True)
        loss = torch.nn.functional.cross_entropy(y, labels)
        err = y.softmax(1)
        err.scatter_add_(1, labels[:, None], -torch.ones_like(err[:, :1]))
        # Rounding softmax errors to the nearest quarter drops small positive
        # terms while keeping the negative target term. Preserve their means.
        def quantize(d):
            q = (d+torch.rand_like(d)).floor() if self.stochastic else d.round()
            return q.clamp(-4, 4).to(torch.int8)
        e = quantize(err*4)
        # Hidden derivative: E @ W2. Encode signed E by adding a constant.
        back = self.v.mm((e+4).byte(), self.w2.w.T, 4, "backward")
        dh = (back-4*self.w2.w.sum(0, dtype=torch.int32))*gate
        dh = quantize(dh/4)
        # Weight gradients: dH.T @ X and E.T @ H. Transpose so X and H
        # are unsigned activations and the quantized derivatives are weights.
        g1 = torch.cat([self.v.mm(part.T, dh.T, 1, "gradient").T for part in x.split(256, 1)], 1)
        g2 = self.v.mm(h.T, e.T, 4, "gradient").T
        self.w1.step(g1, lr)
        self.w2.step(g2, lr*.75)
        return loss

    def accuracy(self, imgs, labels):
        pred = []
        for raw in imgs.split(256):
            if len(raw) < 256:
                raw = torch.cat((raw, raw[:1].expand(256-len(raw), -1, -1)))
            pred.append(self.forward(self.inputs(raw), False)[0].argmax(1))
        self.v.check()
        return int((torch.cat(pred)[:len(labels)] == labels).sum().item())

    def save(self, path):
        meta = {"hevc": np.uint8(1)} if self.hevc else {}
        np.savez_compressed(path, q1=self.w1.w.cpu().numpy(), q2=self.w2.w.cpu().numpy(),
                            b1=np.zeros(256, np.float32), b2=np.zeros(10, np.float32),
                            s1=self.s1, s2=self.s2, hs=self.hs, **meta)


def augment(images, grid):
    """Small random integer shifts and row shears; sampling stays on the GPU."""
    n = len(images)
    y, x = grid
    sy, sx = (torch.randn(2, n, 1, 1, device="cuda")*.74).round().clamp(-2, 2).long()
    shear = torch.rand(n, 1, 1, device="cuda")*.30-.15
    rows = (y+sy).clamp(0, 27)
    cols = (x+sx+(shear*(y-14)).round().long()).clamp(0, 27)
    return images.flatten(1).gather(1, (28*rows+cols).flatten(1)).view_as(images)


@torch.no_grad()
def main(args):
    torch.manual_seed(9201)
    torch.set_float32_matmul_precision("highest")
    imgs, labels = load(False)
    imgs, labels = cuda(imgs.copy()), cuda(labels.copy()).long()
    valid, gold = imgs[55000:], labels[55000:]
    noisy = dirty(valid)
    with ExitStack() as stack:
        net = Network(stack, not args.no_verify, not args.nearest, args.hevc)
        axis = torch.arange(28, device="cuda")
        grid = torch.meshgrid(axis, axis, indexing="ij")
        start = net.accuracy(valid, gold)
        log(random_validation=start/len(gold), seed=9201, batch=256,
            parameters=256*768+256*10, epochs=args.epochs, verify=net.v.verify,
            lr=args.lr, stochastic=net.stochastic, hevc=args.hevc, augment=args.augment)
        best = -1
        for ep in range(args.epochs):
            tic = time.monotonic()
            lr = args.lr*(.08+.92*(1-ep/args.epochs)**1.25)
            order = torch.randperm(55000, device="cuda")[:55000//256*256].view(-1, 256)
            losses = []
            for j, idx in enumerate(order):
                a = imgs[idx]
                if args.augment:
                    a = augment(a, grid)
                if j%2:
                    a = dirty(a, seed=811+j+ep*991)
                losses.append(net.train(a, labels[idx], lr))
            net.v.check()
            u = net.accuracy(valid, gold)
            n = net.accuracy(noisy, gold)
            improved = u+n > best
            if improved:
                net.save(args.out)
                best = u+n
            log(epoch=ep+1, lr=lr, loss=torch.stack(losses).mean().item(), clean=u/5000,
                noisy=n/5000, best_combined=best/10000, seconds=time.monotonic()-tic,
                changed=sum((p.initial != p.master).sum().item() for p in (net.w1, net.w2)),
                saved=improved, errors=net.v.errors.item(), **net.v.count)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1.2)
    p.add_argument("--out", type=Path, default=Path("work/video.npz"))
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--nearest", action="store_true", help="Reproduce the initial biased rounding trial")
    p.add_argument("--hevc", action="store_true", help="Use an HEVC P-slice for the hidden activation")
    p.add_argument("--augment", action="store_true", help="Train with random translations and shear")
    main(p.parse_args())
