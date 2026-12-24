"""Two NVENC queues feeding HEVC rectification and causal AV1 restoration.

The input is a signed binary code. Each row of the learned weight matrix has
256 signed coefficients. Half of the channels stay signed; the other half
pass through a quantized HEVC ReLU. AV1 filters both banks in time. Training
uses the transposed temporal operator, an integer straight-through estimator,
NVENC matrix gradients, and AV1 momentum and weight updates.
"""
import torch
import torch.nn.functional as F

from codec import local
from resident import Matrix, Filter
from video_train import Video, VideoSGD


class TensorOps:
    """Training substitute on CUDA, using the exact integer codec formulas.

    Products never exceed 1024 in magnitude. Both the packed features and
    their gradients can therefore use FP32 without rounding integer sums.
    The returned counters explicitly identify emulated work.
    """
    def __init__(self):
        self.verify = False
        self.errors = torch.zeros((), device="cuda", dtype=torch.int64)
        self.count = {}

    def _count(self, key, x):
        self.count[key] = self.count.get(key, 0)+x.numel()
        return x

    def products(self, inputs, weights, phase):
        with torch.autocast("cuda", enabled=False):
            y = (inputs.float() @ weights.float().transpose(-2, -1)).int()
        return self._count("cuda_"+phase+"_dots", y)

    def mm(self, x, w, bits=1, phase="forward"):
        if bits != 1:
            raise ValueError("Only the binary feature path is emulated")
        return self.products(x, w, phase)

    def relu(self, x):
        return self._count("cuda_rectification", ((3*x+16)//32).clamp(0, 15))

    def mix(self, left, mid, right, phase, inertia=False):
        v = (left+14*mid+right+8)//16 if inertia else (left+2*mid+right+2)//4
        return self._count("cuda_"+phase+"_values", v)

    def check(self):
        pass

    def stats(self):
        return dict(self.count)


class Pair(Video):
    """A stream per encoder. Alternate whole 256-example products between them."""
    def __init__(self, stack, verify=False, inference=False, dual=True):
        super().__init__(stack, verify, inference)
        self.streams = [torch.cuda.Stream() for _ in range(2)] if dual else []
        self.training_pair = bool(self.streams) and not inference
        self.rectify = stack.enter_context(Filter(local("hidden-256.hevc")))

    def products(self, inputs, weights, phase):
        # Shared weights in forward; each weight tile is different in backward.
        shared = weights.ndim == 2
        k = weights.shape[-2]
        if inputs.ndim != 3 or inputs.shape[1:] != (256, 256) or \
                not (shared or len(inputs) == len(weights)):
            raise ValueError("Invalid temporal tiles")
        if not self.streams or (len(inputs) < 2 and not self.training_pair):
            out = [self.mm(a, weights if shared else weights[i], phase=phase)
                   for i, a in enumerate(inputs.unbind())]
            return torch.stack(out)
        ops = []
        current = torch.cuda.current_stream()
        for j, s in enumerate(self.streams):
            key = ("pair", j, k)
            if key not in self.ops:
                with torch.cuda.stream(s):
                    self.ops[key] = self.stack.enter_context(Matrix(256, k, 1, stream=s))
            ops.append(self.ops[key])
            s.wait_stream(current)
        out = []
        try:
            for i, a in enumerate(inputs.unbind()):
                j = i%2
                with torch.cuda.stream(self.streams[j]):
                    out.append(ops[j](a, weights if shared else weights[i]))
        finally:
            for s in self.streams:
                current.wait_stream(s)
            for v in out:
                v.record_stream(current)
        y = torch.stack(out)
        self.add("nvenc_"+phase+"_dots", y.numel())
        if self.verify:
            with torch.autocast("cuda", enabled=False):
                ref = inputs.float() @ weights.float().transpose(-2, -1)
                self.errors += (ref != y).sum()
                self.add("checked_matrix_outputs", y.numel())
        return y

    def relu(self, z):
        x = (z+96).clamp(0, 255).byte().reshape(-1)
        f = F.pad(x, (0, -len(x)%65536), value=96).view(-1, 256, 256)
        out = torch.stack([self.rectify(a) for a in f.unbind()]).reshape(-1)[:len(x)].int().view_as(z)
        self.add("hevc_frames", len(f))
        self.add("hevc_activations", z.numel())
        if self.verify:
            self.errors += (out != ((3*z+16)//32).clamp(0, 15)).sum()
            self.add("checked_hevc_values", z.numel())
        return out


def lagged(p, n, banks, backward):
    """Gather causal taps or their transpose. Never cross a sequence boundary.

    For bank j use delays 4**j and 2*4**j on its signed and rectified halves
    respectively. The far tap is twice the delay. Histories therefore cover
    4, 16, or 64 tokens, including when a cache arrives one token at a time.
    """
    past = 0 if backward else 4**banks
    sign = 1 if backward else -1
    pairs = []
    for i, group in enumerate(p.chunk(2*banks, -1)):
        base = sign*(1 << i)
        pairs.append([group[:, past+j*base:past+j*base+n] for j in (1, 2)])
    near, far = zip(*pairs, strict=True)
    return torch.cat(near, -1), torch.cat(far, -1)


def temporal(z, backward, mix, banks=1):
    # The signed channels use the two previous tokens. The rectified channels
    # use lags 2 and 4. Pad the time axis inside each sequence independently.
    if banks != 1:
        h = 4**banks
        p = F.pad(z, (0, 0, 0, h) if backward else (0, 0, h, 0))
        near, far = lagged(p, z.size(1), banks, backward)
        return mix(far, z, near, "backward" if backward else "forward")
    a, b = z.chunk(2, -1)
    if backward:
        p = F.pad(z, (0, 0, 0, 4))
        n = z.size(1)
        near = torch.cat((p[:, 1:n+1, :a.size(2)], p[:, 2:n+2, a.size(2):]), -1)
        far = torch.cat((p[:, 2:n+2, :a.size(2)], p[:, 4:, a.size(2):]), -1)
        return mix(far, z, near, "backward")
    return cached(z, z.new_zeros(z.size(0), 4, z.size(2)), mix)[0]


def cached(z, hist, mix, banks=1):
    if hist.shape != (z.size(0), 4**banks, z.size(2)):
        raise ValueError("Unexpected causal feature history")
    p = torch.cat((hist, z), dim=1)
    if banks != 1:
        near, far = lagged(p, z.size(1), banks, False)
        return mix(far, z, near, "forward"), p[:, -(4**banks):].contiguous()
    k = z.size(-1)//2
    near = torch.cat((p[:, 3:-1, :k], p[:, 2:-2, k:]), -1)
    far = torch.cat((p[:, 2:-2, :k], p[:, :-4, k:]), -1)
    return mix(far, z, near, "forward"), p[:, -4:].contiguous()


class FolioStem:
    def __init__(self, video, channels=64, weight=None, *, banks=1):
        self.video = video
        if not 1 <= banks <= 3:
            raise ValueError("Expected one to three video banks")
        self.banks = banks
        self.history = 4**banks
        if weight is None:
            self.opt = VideoSGD(video, torch.randn(channels*banks, 256, device="cuda")*1.6,
                                groups=banks)
            self.w = self.opt.w
        else:
            self.w = weight
            self.opt = None
        self.channels = len(self.w)
        if self.channels%(2*banks) or not 10*banks <= self.channels <= 256*banks or \
                self.w.shape != (self.channels, 256):
            raise ValueError("Use an even number of channels per bank")
        self.per_bank = self.channels//banks

    def reference(self):
        return FolioStem(None, weight=self.w, banks=self.banks)

    def lookup(self, bits):
        if bits.ndim != 3 or bits.size(-1) != self.banks*256:
            raise ValueError("Each bank requires a separate 256-bit code")
        if self.banks == 1:
            return self._lookup(bits, self.w)
        return torch.cat([self._lookup(x.contiguous(), w) for x, w in
                          zip(bits.split(256, -1), self.w.chunk(self.banks), strict=True)], -1)

    def _lookup(self, bits, w):
        x = bits.reshape(-1, 256)
        if self.video is None:
            with torch.autocast("cuda", enabled=False):
                y = ((2*x.float()-1) @ w.float().T).int()
        else:
            if getattr(self.video, "training_pair", False):
                # Training holds exactly two NVENC sessions, including when
                # generating intermittent samples with a short prefix.
                tiles = F.pad(x, (0, 0, 0, -len(x)%256)).view(-1, 256, 256)
                y = self.video.products(tiles, w, "forward").flatten(0, 1)[:len(x)]
            elif len(x)%256 == 0 and getattr(self.video, "fixed_rows", None) is None:
                y = self.video.products(x.reshape(-1, 256, 256).contiguous(), w, "forward").flatten(0, 1)
            else:
                y = self.video.mm(x, w)
            y = 2*y-w.sum(1, dtype=torch.int32)
        return y.view(*bits.shape[:2], -1)

    def activation(self, z):
        signed, raw = z.unflatten(-1, (self.banks, self.per_bank)).chunk(2, -1)
        gate = (self.video.relu(raw) if self.video is not None
                else ((3*raw+16)//32).clamp(0, 15))
        return torch.cat((signed.clamp(-127, 127), 8*gate), -1).flatten(-2)

    @staticmethod
    def reference_mix(left, center, right, phase):
        return (left+center*2+right+2)//4

    @torch.no_grad()
    def forward(self, bits, history=None, *, save=False):
        raw = self.lookup(bits)
        z = self.activation(raw)
        mix = self.video.mix if self.video is not None else self.reference_mix
        if history is not None:
            out, past = cached(z, history, mix, self.banks)
            return out.float()/32, past
        out = temporal(z, False, mix, self.banks).float()/32
        if save:
            a, b = raw.unflatten(-1, (self.banks, self.per_bank)).chunk(2, -1)
            mask = torch.cat(((a.abs() < 127).float(), .75*((b > 0) & (b < 160))), -1).flatten(-2)
            return out, mask
        return out

    def ablations(self, bits, *, by_bank=False):
        """Independent CUDA controls with one operator removed at a time."""
        raw = self.lookup(bits)
        z = self.activation(raw)
        signed = raw.clamp(-127, 127)
        effects = {"no_history": ((2*z+2)//4).float()/32,
                   "no_relu": temporal(signed, False, self.reference_mix, self.banks).float()/32}
        if by_bank and self.banks > 1:
            y = temporal(z, False, self.reference_mix, self.banks).float()/32
            for i in range(self.banks):
                t = y.clone()
                t[:, :, i*self.per_bank:(i+1)*self.per_bank].zero_()
                effects[f"no_bank_{i+1}"] = t
        return effects

    @torch.no_grad()
    def gradient(self, bits, delta, mask):
        # Normalize the microbatch before the AV1 adjoint. Requantize after
        # gating so the NVENC weight operand always lies in [-4,4].
        d = delta.float()
        if self.banks == 1:
            rms = torch.rsqrt(d.square().mean()+1e-25)
        else:
            d = d.unflatten(-1, (self.banks, self.per_bank))
            rms = torch.rsqrt(d.square().mean((0, 1, 3), keepdim=True)+1e-25)
        d = (d*rms*22).round().clamp(-127, 127).int().reshape_as(delta)
        a = temporal(d, True, self.video.mix, self.banks)
        a = (a*mask/8).round().clamp(-4, 4).to(torch.int8)
        if self.banks == 1:
            return self._gradient(bits, a)
        return torch.cat([self._gradient(x, g) for x, g in
                          zip(bits.split(256, -1), a.chunk(self.banks, -1), strict=True)])

    def _gradient(self, bits, a):
        a = a.reshape(-1, self.per_bank)
        x = bits.reshape(-1, 256)
        if len(x)%256:
            a = F.pad(a, (0, 0, 0, -len(x)%256))
            x = F.pad(x, (0, 0, 0, -len(x)%256))
        u = x.view(-1, 256, 256).transpose(1, 2).contiguous()
        v = a.view(-1, 256, self.per_bank).transpose(1, 2).contiguous()
        parts = self.video.products(u, v, "backward")
        return (2*parts.sum(0, dtype=torch.int32).T-a.sum(0, dtype=torch.int32)[:, None]).contiguous()

    def update(self, gradient, rate):
        self.opt.step(gradient, rate)
        self.w = self.opt.w
