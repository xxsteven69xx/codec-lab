"""Independent NumPy reference for the demo and offline tests. No GPU required."""
from functools import lru_cache
import json
import time

import numpy as np

from codec import local
from corpus import VOCAB, clean, encode
from digits import Digits, KEEP
from templates import FILTERS, wiener
import av1_tile


def softmax(x):
    ex = np.exp(x-x.max(axis=-1, keepdims=True))
    return ex/ex.sum(axis=-1, keepdims=True)


def norm(x):
    return x/np.sqrt((x*x).mean(-1, keepdims=True)+np.float32(1e-5))


@lru_cache
def digit_model(name):
    return Digits.load(local(name+".npz"))


def center_drawing(x):
    a = x.astype(np.float32)
    y, z = np.indices((28, 28), dtype=np.float32)
    idx = np.nonzero(a >= 24)
    if not idx[0].size:
        return x
    scale = max(.5, (max(np.ptp(i) for i in idx)+1)/20)
    cy, cx = (a*y).sum()/a.sum(), (a*z).sum()/a.sum()
    y, z = (y-13.5)*scale+cy, (z-13.5)*scale+cx
    y0, x0 = np.floor(y).astype(int), np.floor(z).astype(int)
    dy, dx = y-y0, z-x0
    padded = np.pad(a, 1)
    def sample(j, i):
        return padded[(y0+j+1).clip(0, 29), (x0+i+1).clip(0, 29)]
    out = (1-dy)*((1-dx)*sample(0, 0)+dx*sample(0, 1))+dy*((1-dx)*sample(1, 0)+dx*sample(1, 1))
    return out.round().astype(np.uint8)


def digit(req):
    name = req["model"]
    learned = name in ("learned", "video", "tricodec")
    model = digit_model("robust" if name == "learned" else name)
    spec = json.loads(local("learned.json").read_text())
    taps = req.get("taps", spec["taps"] if learned else FILTERS["blur"])
    packet = av1_tile.tile(taps)
    threshold = spec["threshold"] if learned else 100
    amount = req["noise"]/100
    rng = np.random.default_rng(req["seed"])
    raw = np.asarray(req["pixels"], np.uint8).reshape(28, 28)
    if req.get("drawing"):
        raw = center_drawing(raw)
    u = rng.random(raw.shape)
    x = raw+rng.standard_normal(raw.shape)*(amount*54)
    x = np.where(u < .035*amount, 255, np.where(u > 1-.035*amount, 0, x))
    x = np.rint(x).clip(0, 255).astype(np.uint8)
    start = time.perf_counter()
    filtered = wiener(np.pad(x, 2), taps)[2:-2, 2:-2]
    features = (np.stack([x, filtered]).reshape(2, 784)[:, KEEP] >= threshold).astype(np.float32)
    z, (first, _, hidden, *_) = model.forward(features)
    ms = (time.perf_counter()-start)*1000
    parts = model.q1.reshape(256, 3, 256).astype(np.int32)
    sums = parts.sum(2)
    dots = (parts*features[1].reshape(3, 256).astype(np.int32)).sum(2)
    costs = 8*(1024+sums-2*dots)
    if not np.array_equal(dots.sum(1), first[1]):
        raise ArithmeticError("Decomposed dot products differ")
    return dict(backend="numpy", ms=ms, raw=x.ravel().tolist(), filtered=filtered.ravel().tolist(),
                scores=softmax(z).tolist(), hidden=hidden[1].astype(int).tolist(),
                costs=costs.tolist(), sums=sums.tolist(), dots=dots.tolist(),
                bias=model.b1.tolist(), s1=model.s1, hs=model.hs, nvenc_dots=0, submissions=0,
                taps=taps, tile=packet.hex(), threshold=threshold, hevc=model.hevc,
                filter="custom" if "taps" in req else "learned" if learned else "blur")


class Text:
    """A standalone CPU implementation of the exported integer model."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.p = {k: f[k] for k in f.files}
        if str(self.p["vocab"]) != VOCAB:
            raise ValueError("Incompatible vocabulary")
        self.weights = {k[:-7]: v.astype(np.float32) for k, v in self.p.items() if k.endswith(".weight")}
        self.depth, self.heads, self.window = (int(self.p[k]) for k in ("depth", "heads", "window"))

    def project(self, x, key):
        relu = key.endswith(".down")
        sx = np.maximum(abs(x).max(-1, keepdims=True)/(15 if relu else 7), 1.e-7)
        q = np.rint(x/sx).clip(0 if relu else -7, 15 if relu else 7)
        return (q @ self.weights[key].T)*sx*self.p[key+".scale"]

    def forward(self, tokens, cache=None):
        pos = cache[0][0].shape[1] if cache else 0
        t, h = len(tokens), self.heads
        if pos+t > self.window or t < 1:
            raise ValueError("Invalid context length")
        x = self.p["token"][tokens]+self.p["pos"][pos:pos+t]
        for i in range(self.depth):
            def p(a, name):
                return self.project(a, f"blocks.{i}.{name}")
            n = norm(x)
            q, k = np.split(p(n, "qk"), 2, axis=1)
            q, k, v = (a.reshape(t, h, -1).transpose(1, 0, 2) for a in (q, k, p(n, "v")))
            if cache is not None:
                if pos:
                    k = np.concatenate([cache[i][0], k], axis=1)
                    v = np.concatenate([cache[i][1], v], axis=1)
                    cache[i] = k, v
                else:
                    cache.append((k, v))
            att = q @ k.transpose(0, 2, 1)/np.float32(q.shape[-1]**.5)
            if t > 1:
                att[:, np.triu_indices(t, k=1)[0], np.triu_indices(t, k=1)[1]+pos] = -np.inf
            x += p((softmax(att) @ v).transpose(1, 0, 2).reshape(t, -1), "out")
            x += p(np.maximum(p(norm(x), "up"), 0), "down")
        return self.project(norm(x), "head")

    def generate(self, req):
        seed, length, temp = req["seed"], req["length"], req["temperature"]
        rng = np.random.default_rng(seed)
        prompt = (clean(req["prompt"]) + (" " if req["prompt"].endswith(" ") else "") or "\n")[-self.window:]
        seq = encode(prompt).tolist()
        cache, x = [], seq
        start = time.perf_counter()
        for _ in range(length):
            if cache and cache[0][0].shape[1] == self.window:
                cache.clear()
                x = seq[-self.window//2:]
            logits = self.forward(np.asarray(x), cache)[-1]
            if temp:
                order = np.argsort(-logits)[:10]
                next_id = order[(logits[order]/temp - np.log(rng.exponential(size=10))).argmax()]
            else:
                next_id = logits.argmax()
            x = [int(next_id)]
            seq.extend(x)
        elapsed = time.perf_counter()-start
        return dict(backend="numpy", prompt=prompt, sample="".join(VOCAB[i] for i in seq[-length:]),
                    characters=length, temperature=temp, seed=seed, top_k=10,
                    projections=length*(5*self.depth+1), nvenc_dots=0, submissions=0,
                    ms=elapsed*1e3, chars_sec=length/elapsed)


class Offline:
    def __init__(self):
        self.lm = Text(local("textnet.npz"))
    def __call__(self, req):
        if req["action"] == "digit":
            return digit(req)
        if req["action"] == "generate" and req.get("model", "text") == "text":
            return self.lm.generate(req)
        raise ValueError("This experiment requires the Tower GPU worker")
    def close(self):
        pass
