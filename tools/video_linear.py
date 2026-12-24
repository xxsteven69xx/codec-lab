"""Post-training quantization for running all the large GPT's projections on NVENC.

For a weight q in [-40, 40], h = floor((q+4)/9), l = q-9*h.
Both h and l lie in [-4, 4]. A signed activation is stored as a byte
with a +127 offset. The GPU adds the tiles, removes the constant and
rescales only after both hardware products have been combined.
"""
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from resident import Matrix, paired


def decompose(q):
    high = (q+4)//9
    return high.to(torch.int8).contiguous(), (q-9*high).to(torch.int8).contiguous()


def pack(w):
    """Pad columns/rows once and return 256 × 256 signed weight pairs."""
    data = F.pad(w, (0, -w.size(1)%256, 0, -len(w)%256))
    return [[decompose(tile) for tile in group.split(256, 1)] for group in data.split(256, 0)]


class Packed:
    """Quantized matrix in [output tile, input tile, 256, 256] order."""
    def __init__(self, w):
        padded = F.pad(w, (0, -w.size(1)%256, 0, -len(w)%256))
        self.out_tiles, self.in_tiles = (v//256 for v in padded.shape)
        pair = padded.view(self.out_tiles, 256, self.in_tiles, 256).transpose(1, 2)
        self.digits = decompose(pair.reshape(-1, 256))
        self.views = {}
        self.arrays = {}

    def grouped_arrays(self, groups):
        if groups not in self.arrays:
            def reshape(w):
                if len(w)%(256*groups):
                    w = F.pad(w, (0, 0, 0, -len(w)%(256*groups)))
                return w.view(-1, groups*256, 256)
            self.arrays[groups] = tuple(reshape(w) for w in self.digits)
        return self.arrays[groups]

    def grouped(self, groups):
        if groups not in self.views:
            height = groups*256
            n = self.in_tiles*self.out_tiles
            def split(w):
                if n%groups:
                    w = F.pad(w, (0, 0, 0, -n%groups*256))
                return w.split(height)
            self.views[groups] = list(zip(*(split(w) for w in self.digits), strict=True))
        return self.views[groups]


def quantize(w, limit=40):
    scale = (w.abs().amax(1)/limit).clamp_min(1.e-9)
    return (w/scale[:, None]).round().clamp(-limit, limit), scale


class Linear:
    """Use the same per-token and per-output scales in CUDA and video mode."""
    def __init__(self, video=None, verify=False, parallel=True, *, groups=6, bits=8, tight=False, native=False):
        if not 4 <= bits <= 8 or not 1 <= groups <= 256//bits:
            raise ValueError("Invalid NVENC grouping or bit count")
        self.video = video
        self.verify = verify
        self.parallel = video is not None and parallel
        self.groups, self.bits, self.tight = groups, bits, tight
        self.native = native
        self.limit = (1 << (bits-1))-1
        self.streams = [torch.cuda.Stream() for _ in range(2)] if self.parallel else []
        self.cache = {}
        self.overrides = {}
        self.ops = {}
        self.errors = torch.zeros((), device="cuda", dtype=torch.int64)
        self.calls = self.outputs = self.checked = 0
        self.closed_calls = self.closed_dots = 0
        if video is not None:
            video.stack.callback(self.close)

    def close(self):
        try:
            self.check()
        finally:
            for op in self.ops.values():
                op.close()
            self.ops.clear()

    def prepare(self, weight):
        key = id(weight)
        if key in self.cache:
            original, version, data = self.cache[key]
            if weight is original and version == weight._version:
                return data
        k, width = weight.shape
        if k % 256 or width > 4096 or (width > 256 and width % 256):
            raise ValueError("Unexpected projection shape")
        q, scale = quantize(weight)
        if key in self.overrides:
            q = self.overrides[key].float()
        parts = self.pack(q.int()) if self.video is not None else []
        data = (q, scale, self.limit*q.int().sum(1, dtype=torch.int32), parts)
        self.cache[key] = (weight, weight._version, data)
        return data

    def pack(self, w):
        return Packed(w) if self.parallel else pack(w)

    def geometry(self, n):
        if not self.tight:
            return 1 if n == 1 else 8 if n <= 8 else 32
        # Give a short prefill exactly the requested height. Longer matrices
        # share a large session; never exceed H.264's 4096 pixel limit.
        if n <= 256//self.bits:
            return n
        return min(range(16, 256//self.bits+1), key=lambda r: ((-n)%r, -r))

    def make_room(self, rows):
        if not self.tight:
            return
        # Keep one decode and one prefill session per queue. The worker can
        # then share the board with the two-encoder trainer and a stem.
        sizes = list(dict.fromkeys(key[1] if isinstance(key, tuple) else key for key in self.ops))
        live = [n for n in sizes if n != 1]
        if rows == 1 or rows in live or not live:
            return
        for key in list(self.ops):
            if (key[1] if isinstance(key, tuple) else key) == live[0]:
                op = self.ops.pop(key)
                op.check()
                op.close()
                self.closed_dots += op.dots
                self.closed_calls += op.calls

    def project(self, x, tiles, offsets):
        if self.parallel:
            return self.dual(x, tiles, offsets)
        # Keep session count bounded during arbitrary-length prefill and decode.
        rows = self.geometry(len(x))
        self.make_room(rows)
        if rows not in self.ops:
            self.ops[rows] = Matrix(rows, 256, self.bits)
        op = self.ops[rows]
        u = (x+self.limit).byte()
        padded = F.pad(u, (0, -u.size(1)%256, 0, -len(x)%rows), value=self.limit)
        # Each activation tile is shared by all 256-wide groups of output rows.
        xs = [t.contiguous().split(rows) for t in padded.split(256, 1)]
        chunks = []
        for group in tiles:
            total = 0
            for activations, (high, low) in zip(xs, group, strict=True):
                a = [op(t, high) for t in activations]
                b = [op(t, low) for t in activations]
                if len(a) == 1:
                    partial = 9*a[0]+b[0]
                else:
                    partial = 9*torch.cat(a)+torch.cat(b)
                total = total+partial
            chunks.append(total[:len(x)])
        return torch.cat(chunks, 1)[:, :len(offsets)]-offsets

    def dual(self, x, tiles, offsets):
        """Two independent NVENC queues: high and low balanced base-9 digits.

        In single-token generation, stack unrelated 256-wide products in
        one frame. All other shapes use the frame height to batch examples.
        """
        rows = self.geometry(len(x))
        self.make_room(rows)
        groups = self.groups if rows == 1 else 1
        ops = []
        for i, s in enumerate(self.streams):
            key = (i, rows, groups)
            if key not in self.ops:
                with torch.cuda.stream(s):
                    self.ops[key] = Matrix(rows*groups, 256, self.bits, stream=s, groups=groups)
            ops.append(self.ops[key])
        no, ni = tiles.out_tiles, tiles.in_tiles
        u = F.pad((x+self.limit).byte(), (0, -x.size(1)%256, 0, -len(x)%rows), value=self.limit)
        if u.size(1) != ni*256:
            raise ValueError("Inconsistent input and weight tile count")
        if self.native:
            if groups > 1:
                repeat = u.view(ni, 256).repeat(no, 1)
                a = F.pad(repeat, (0, 0, 0, -(no*ni)%groups), value=self.limit).view(-1, 1, groups, 256)
            else:
                a = u.view(len(u), ni, 256).transpose(0, 1).contiguous().view(ni, -1, rows, 256)
            hi, lo = paired(ops, a, tiles.grouped_arrays(groups))
            n = no*ni*len(u)
            blocks = 9*hi[:n]+lo[:n]
            y = blocks.view(no, ni, len(u), 256).sum(1, dtype=torch.int32)
            return y.transpose(0, 1).reshape(len(u), -1)[:len(x), :len(offsets)]-offsets
        parts = tiles.grouped(groups)
        if groups > 1:
            repeat = u.view(ni, 256).repeat(no, 1)
            a = F.pad(repeat, (0, 0, 0, -(no*ni)%groups), value=self.limit)
            jobs = list(zip(a.split(groups), parts, strict=True))
        else:
            xs = [v.contiguous().split(rows) for v in u.split(256, 1)]
            jobs = [(a, pair) for k, pair in enumerate(parts) for a in xs[k%ni]]
        current = torch.cuda.current_stream()
        outputs = [[], []]
        for s in self.streams:
            s.wait_stream(current)
        try:
            for a, pair in jobs:
                for j in range(2):
                    with torch.cuda.stream(self.streams[j]):
                        outputs[j].append(ops[j](a, pair[j]))
        finally:
            # Source and destination allocations belong to different streams.
            # The waits protect inputs, record_stream protects returned outputs.
            for s, items in zip(self.streams, outputs, strict=True):
                current.wait_stream(s)
                for y in items:
                    y.record_stream(current)
        n = no*ni*len(u)
        blocks = 9*torch.cat(outputs[0])[:n]+torch.cat(outputs[1])[:n]
        y = blocks.view(no, ni, len(u), 256).sum(1, dtype=torch.int32)
        return y.transpose(0, 1).reshape(len(u), -1)[:len(x), :len(offsets)]-offsets

    @torch.no_grad()
    def adapt(self, model, stem, base, path):
        """A training overlay updates only projections, leaving input lookup fixed."""
        with np.load(path, allow_pickle=False) as f:
            if str(f["base"]) != hashlib.sha256(base.read_bytes()).hexdigest():
                raise ValueError("The adaptation and original checkpoint do not match")
            for name, w in model.named_parameters():
                if w.ndim != 2 or not name.endswith(".weight"):
                    continue
                change = f[name]
                if change.dtype != np.int8 or tuple(change.shape) != tuple(w.shape):
                    raise ValueError("Incompatible weight delta")
                q, _ = quantize(w)
                adjusted = q+torch.as_tensor(change, device=w.device)
                if adjusted.abs().max().item() > 40:
                    raise ValueError("Weight delta exceeds the two-digit range")
                self.overrides[id(w)] = adjusted.to(torch.int8)
            if f["stem"].dtype != np.int8 or tuple(f["stem"].shape) != tuple(stem.w.shape) or \
                    int(np.abs(f["stem"].astype(np.int16)).max()) > 4:
                raise ValueError("Incompatible adapted temporal branch")
            stem.w = torch.as_tensor(f["stem"], device="cuda")
        self.cache.clear()

    @torch.no_grad()
    def __call__(self, a, weight):
        # Accumulate very wide matrices in parts so that even an all-positive
        # extreme stays within the exact range of FP32 before the int32 sum.
        with torch.autocast("cuda", enabled=False):
            w, sw, correction, tiles = self.prepare(weight)
            f = a.reshape(-1, a.size(-1)).float()
            scale = (f.abs().amax(1, keepdim=True)/self.limit).clamp_min(1.e-9)
            x = (f/scale).round().clamp(-self.limit, self.limit)
            self.calls += 1
            self.outputs += len(x)*len(w)
            if self.video is None or self.verify:
                if x.size(1) <= 3072:
                    ref = x @ w.T
                else:
                    ref = sum((a @ b.T).int() for a, b in zip(
                        x.split(2048, 1), w.split(2048, 1), strict=True)).float()
            if self.video is None:
                dots = ref
            else:
                dots = self.project(x, tiles, correction).float()
                if self.verify:
                    self.errors += torch.count_nonzero(dots != ref)
                    self.checked += dots.numel()
            return (dots*scale*sw).view(*a.shape[:-1], len(w))

    def check(self):
        for op in self.ops.values():
            op.check()
        if self.verify and self.errors.item():
            raise ArithmeticError("Mismatched quantized projection")

    def stats(self):
        return dict(linear_projections=self.calls, linear_outputs=self.outputs,
                    linear_checked=self.checked,
                    linear_nvenc_dots=self.closed_dots+sum(o.dots for o in self.ops.values()),
                    linear_submissions=self.closed_calls+sum(o.calls for o in self.ops.values()))
