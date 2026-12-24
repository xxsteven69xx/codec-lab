"""Check the causal features, estimators, optimizer and pipelined transformer end to end."""
from contextlib import ExitStack
import hashlib
from types import SimpleNamespace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from folio import Folio, Shape
from folio_video import FolioStem, Pair, temporal
from novel import log
from train_folio import Synchronous
from video_linear import Linear


class Control:
    @staticmethod
    def products(inputs, weights, phase):
        return (inputs.float() @ weights.float().transpose(-2, -1)).int()

    @staticmethod
    def mm(x, w):
        return (x.float() @ w.float().T).int()

    @staticmethod
    def relu(x):
        return ((3*x+16)//32).clamp(0, 15)

    @staticmethod
    def mix(left, mid, right, phase, inertia=False):
        if inertia:
            return (left+14*mid+right+8)//16
        return (left+2*mid+right+2)//4


def explicit(x, reverse):
    y = 2*x
    for j, side in enumerate(y.chunk(2, -1)):
        u = x.chunk(2, -1)[j]
        for lag in (1+j, 2+2*j):
            if reverse:
                side[:, :-lag] += u[:, lag:]
            else:
                side[:, lag:] += u[:, :-lag]
    return (y+2)//4


def match(a, b):
    if not torch.equal(a, b):
        raise ArithmeticError(f"{int((a != b).sum())} elements differ (shape {a.shape})")
    return a.numel()


@torch.no_grad()
def branch():
    torch.manual_seed(61)
    with ExitStack() as stack:
        engine = Pair(stack, True)
        s = FolioStem(engine)
        control = FolioStem(Control(), weight=s.w)
        n = 0
        for count in (1, 2, 5, 17, 256, 512):
            x = torch.randint(2, (4, count, 256), dtype=torch.uint8, device="cuda")
            y, mask = s.forward(x, save=True)
            v, mask_ref = control.forward(x, save=True)
            n += match(y, v)+match(mask, mask_ref)
            z = control.activation(control.lookup(x))
            n += match(y*32, explicit(z, False))
            n += match(temporal(z, True, engine.mix), explicit(z, True))
            # Both cached history and padded VJP, including partial tiles.
            h = torch.zeros((4, 4, 64), device="cuda", dtype=torch.int32)
            out = []
            for a in x.split(28, dim=1):
                value, h = s.forward(a, h)
                out.append(value)
            n += match(torch.cat(out, dim=1), y)
            d = torch.randn_like(y)/1000
            g = s.gradient(x, d, mask)
            n += match(g, control.gradient(x, d, mask))
            u = (d*torch.rsqrt(d.square().mean()+1e-25)*22).round().clamp(-127, 127).int()
            grad = (explicit(u, True)*mask/8).round().clamp(-4, 4).reshape(-1, 64)
            n += match(g, grad.T @ (2*x.reshape(-1, 256).float()-1))
        engine.check()
        log(test="folio_features", compared=n, **engine.stats(), errors=0)


def replay(pair, pipeline):
    torch.manual_seed(76511)
    with ExitStack() as stack:
        # A deterministic software attention kernel isolates the codec and
        # stream changes from flash-attention gradient summation order.
        stack.enter_context(sdpa_kernel(SDPBackend.MATH))
        m = Folio(Shape(width=256, depth=2, inner=512, window=256, channels=64)).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=.0005, fused=True)
        v = Pair(stack, True, dual=pair) if pair is not None else Control()
        s = FolioStem(v)
        train = Synchronous(m, s, opt, SimpleNamespace(batch=6, micro=2, pipeline=pipeline))
        checks = []
        digest = hashlib.sha256()
        for j in range(4):
            x = torch.randint(5, 8192, (6, 257), device="cuda")
            loss, norm = train(x, .38)
            if pair is not None:
                v.check()
            if not torch.isfinite(loss+norm):
                raise ArithmeticError("Training diverged")
            tensors = [loss, norm, s.w, s.opt.master, s.opt.velocity, *m.parameters()]
            for state in opt.state.values():
                tensors.extend(state.values())
            for a in tensors:
                digest.update(a.detach().cpu().numpy().tobytes())
            checks.append(digest.hexdigest())
        if not (s.opt.initial != s.opt.master).any():
            raise ArithmeticError("No video weight updates")
        log(test="folio_train", pair=pair, pipeline=pipeline, microbatches=12,
            final_loss=loss.item(), sha256=checks[-1], steps=4,
            counters=v.stats() if pair is not None else {}, errors=0)
        return checks


@torch.no_grad()
def projections():
    torch.manual_seed(287)
    for bits in (4, 5, 6, 7, 8):
        with ExitStack() as stack:
            op = Linear(Pair(stack, True), True, groups=4, bits=bits, tight=True, native=True)
            ref = Linear(bits=bits)
            n = 0
            for t, k, width in ((1, 768, 64), (1, 2304, 768), (1, 4096, 768),
                                (1, 768, 2048), (3, 256, 512), (8, 256, 256),
                                (13, 256, 256), (7, 256, 256), (67, 256, 512), (1, 512, 256)):
                a = torch.randn((1, t, width), device="cuda")
                w = torch.randn((k, width), device="cuda")
                a[..., 0].zero_()
                w[0].zero_()
                n += match(op(a, w), ref(a, w))
            op.check()
            log(test="folio_project", bits=bits, compared=n, errors=0, **op.stats())


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    branch()
    baseline = replay(None, False)
    for pair, pipeline in ((False, False), (True, False), (True, True)):
        if baseline != replay(pair, pipeline):
            raise ArithmeticError("Pipeline or ASIC implementation changed training")
    projections()
