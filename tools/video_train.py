"""Integer training primitives on H.264 motion estimation and AV1 restoration.

CUDA handles layout, quantization, scales and elementwise nonlinearities.
There is no host readback in a training step. Verification, when enabled,
accumulates discrepancies on the GPU without substituting software results.
"""
import torch
import torch.nn.functional as F

from codec import local
from resident import Av1, Matrix


class Video:
    """Session pool. Count forward, backward and optimizer work independently."""
    def __init__(self, stack, verify=False, inference=False):
        self.stack, self.verify = stack, verify
        self.errors = torch.zeros((), device="cuda", dtype=torch.int64)
        self.ops = {}
        self.fixed_rows = None
        self.quarter = stack.enter_context(Av1(local("quarter-256-8.ivf")))
        self.inertia = None if inference else stack.enter_context(Av1(local("inertia-256-8.ivf")))
        self.count = {}

    def add(self, name, n):
        self.count[name] = self.count.get(name, 0)+n

    def check(self):
        for op in self.ops.values():
            op.check()
        if self.verify and self.errors.item():
            raise ArithmeticError(f"{self.errors.item()} incorrect video operations")

    def mm(self, x, w, bits=1, phase="forward"):
        """x @ w.T, unsigned x, signed W. Pad to 256 input coefficients."""
        rows = min(256//bits, len(x))
        rows = max(rows, (4+bits-1)//bits)
        k = len(w)
        # Bound the number of live NVENC sessions when a server sees many
        # prompt lengths. Decode one token with four rows; batch longer inputs.
        if bits == 1 and k in (16, 32, 64, 96) and rows > 4:
            rows = 32 if rows <= 32 else 256
        if self.fixed_rows is not None and bits == 1 and phase == "forward":
            rows = self.fixed_rows
        if x.size(1) != w.size(1) or w.size(1) > 256:
            raise ValueError("Incompatible matrix shapes")
        key = rows, k, bits
        if key not in self.ops:
            self.ops[key] = self.stack.enter_context(Matrix(rows, k, bits))
        op = self.ops[key]
        u = x.contiguous() if x.size(1) == 256 and len(x)%rows == 0 else F.pad(
            x, (0, 256-x.size(1), 0, -len(x)%rows)).contiguous()
        v = w.contiguous() if w.size(1) == 256 else F.pad(w, (0, 256-w.size(1))).contiguous()
        parts = [op(tile, v) for tile in u.split(rows)]
        y = (parts[0] if len(parts) == 1 else torch.cat(parts))[:len(x)]
        self.add("nvenc_"+phase+"_dots", len(u)*k*bits)
        if self.verify:
            with torch.autocast("cuda", enabled=False):
                self.errors += torch.count_nonzero(y != x.float() @ w.float().T)
            self.add("checked_matrix_outputs", y.numel())
        return y

    def mix(self, left, center, right, phase="forward", inertia=False):
        """Signed triplets [-128,127] at columns [3j, 3j+1, 3j+2] of a frame."""
        op = self.inertia if inertia else self.quarter
        if op is None or left.shape != center.shape or center.shape != right.shape:
            raise ValueError("Invalid AV1 arithmetic operands")
        n = center.numel()
        triplets = (torch.stack((left, center, right), dim=-1)+128).byte().view(n, 3)
        rows = F.pad(triplets, (0, 0, 0, -n%(256*85)), value=128).view(-1, 256, 255)
        frames = F.pad(rows, (0, 1), value=128)
        result = torch.stack([op(f) for f in frames.unbind(0)])
        y = result[:, :, 1:255:3].reshape(-1)[:n].int().view_as(center)-128
        self.add("nvdec_"+phase+"_values", n)
        self.add("nvdec_frames", len(frames))
        if self.verify:
            c, den = (14, 16) if inertia else (2, 4)
            gold = (left.int()+c*center.int()+right.int()+den//2)//den
            self.errors += torch.count_nonzero(y != gold)
            self.add("checked_av1_values", n)
        return y

    def stats(self):
        return {**self.count, "submissions": sum(op.calls for op in self.ops.values())}

    def causal(self, z, backward=False):
        """A two-lag causal temporal filter. The adjoint looks forward instead."""
        if backward:
            y = F.pad(z, (0, 0, 0, 2))
            return self.mix(y[:, 2:], z, y[:, 1:-1], "backward")
        y = F.pad(z, (0, 0, 2, 0))
        return self.mix(y[:, :-2], z, y[:, 1:-1])


class VideoSGD:
    """Layer-RMS scaled stochastic SGD with integer momentum and master weights.

    AV1 inertia uses [1,14,1]/16 to update momentum; [1,2,1]/4
    at twice the signed input scale performs an exact integer addition.
    """
    def __init__(self, video, weights, stochastic=True, *, factor=14, bound=56, groups=1):
        self.video = video
        self.stochastic = stochastic
        if not 1 <= bound <= 63 or factor <= 0 or groups <= 0 or len(weights)%groups:
            raise ValueError("Invalid AV1 master weight scale")
        self.factor, self.bound, self.groups = factor, bound, groups
        self.master = (weights*factor).round().clamp(-bound, bound).int()
        self.velocity = torch.zeros_like(self.master)
        self.initial = self.master.clone()
        self.trace = None
        self.refresh()

    def refresh(self):
        self.w = (self.master/self.factor).round().to(torch.int8)

    @torch.no_grad()
    def step(self, grad, lr):
        a = grad.float()
        if self.groups == 1:
            gain = torch.rsqrt(a.square().mean()+1.e-8)*48
        else:
            # Each video bank sees gradients at a different residual depth.
            # Scale them independently before sharing AV1 frame submissions.
            gain = torch.rsqrt(a.view(self.groups, -1).square().mean(1)+1.e-8)*48
            gain = gain.repeat_interleave(len(a)//self.groups)[:, None]
        # Half-up AV1 rounding alone leaves small integer velocities stuck
        # forever when the gradient vanishes. Add uniform dither to one tap;
        # its sum with AV1's +8 is uniform over 0..15, so E[v'] is unbiased.
        limit = 120 if self.stochastic else 127
        g = (a*gain).round().clamp(-limit, limit).int()
        left = g+torch.randint_like(g, -8, 8) if self.stochastic else g
        if self.trace is not None:
            self.trace = dict(gradient=grad, left=left, right=g, velocity_before=self.velocity,
                              master_before=self.master, weight_before=self.w)
        self.velocity = self.video.mix(left, self.velocity, g, "momentum", inertia=True)
        real = self.velocity*(-lr/48)
        step = (real+torch.rand_like(real)).floor().clamp(-60, 60).int()
        update = 2*step
        self.master = self.video.mix(update, 2*self.master, update, "update").clamp(-self.bound, self.bound)
        self.refresh()
        if self.trace is not None:
            self.trace.update(velocity=self.velocity, step=step, master=self.master, weight=self.w)


class TemporalStem:
    """A trainable, causal feature branch for the subword transformer.

    For each token, 256 binary embedding features project onto learned channels.
    The AV1 kernel combines each result with its two preceding positions.
    Sign extraction is detached; only the projection matrix is learned here.
    """
    def __init__(self, video, channels=16, weight=None):
        self.video = video
        if weight is None:
            self.opt = VideoSGD(video, torch.randn(channels, 256, device="cuda")*1.6)
            self.w = self.opt.w
        else:
            self.w = weight
            self.opt = None

    @torch.no_grad()
    def forward(self, bits, history=None):
        b, t, d = bits.shape
        if d != 256:
            raise ValueError("The video stem requires 256 binary input features")
        z = self.video.mm(bits.reshape(-1, 256), self.w)
        z = (2*z-self.w.sum(1, dtype=torch.int32)).reshape(b, t, -1).clamp(-127, 127)
        if history is not None:
            a = torch.cat((history, z), 1)
            out = self.video.mix(a[:, :-2], z, a[:, 1:-1])
            return out.float()/32, a[:, -2:].contiguous()
        return self.video.causal(z).float()/32

    @torch.no_grad()
    def backward_and_step(self, bits, delta, rate):
        # Global scale for the whole batch. A scale cancels in RMS-normalized SGD.
        d = delta.float()
        d = (d*torch.rsqrt(d.square().mean()+1.e-25)*22).round().clamp(-127, 127).int()
        grad = self.video.causal(d, backward=True)
        grad = (grad/8).round().clamp(-4, 4).to(torch.int8).reshape(-1, len(self.w))
        x = bits.reshape(-1, 256)
        if len(x)%256:
            # Pad only after the causal adjoint has run. Empty positions
            # contribute zero to the signed-bit weight gradient.
            grad = F.pad(grad, (0, 0, 0, -len(x)%256))
            x = F.pad(x, (0, 0, 0, -len(x)%256))
        tiles = x.view(-1, 256, 256).transpose(1, 2).contiguous()
        errors = grad.view(-1, 256, len(self.w)).transpose(1, 2).contiguous()
        pieces = [self.video.mm(xi, gi, 1, "backward") for xi, gi in zip(tiles.unbind(), errors.unbind())]
        weight_gradient = 2*torch.stack(pieces).sum(0, dtype=torch.int32).T-grad.sum(0, dtype=torch.int32)[:, None]
        self.opt.step(weight_gradient, rate)
        self.w = self.opt.w
