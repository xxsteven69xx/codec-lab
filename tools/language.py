"""Run the exported character transformer with H.264 or CUDA projections.

The two paths share the tokenization, scaling, attention and sampling code.
In check mode the video result is still the one consumed by the next layer.
"""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from codec import local
from corpus import VOCAB, SPLITS, clean, encode
from resident import Matrix


def log(**fields):
    print(json.dumps(fields), flush=True)


def ids(s):
    # Preserve the space after a prompt such as "once upon a ".
    s = s.lower()
    s = clean(s) + (" " if s.endswith(" ") else "")
    return torch.as_tensor(encode(s or "\n"), device="cuda", dtype=torch.long)[None]


def text(t):
    return "".join(VOCAB[i] for i in t.reshape(-1).tolist())


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-5)


class Transformer:
    """Share sessions by (tile length, output width), keeping all data on GPU 0."""
    def __init__(self, path, backend="nvenc", verify=False, tile=64):
        if backend not in ("nvenc", "cuda") or not 1 <= tile <= 64:
            raise ValueError("Unknown backend or tile length")
        self.backend, self.verify, self.tile = backend, verify, tile
        self.stack, self.ops, self.weights = ExitStack(), {}, {}
        self.outputs = self.projections = 0
        self.errors = torch.zeros((), device="cuda", dtype=torch.int64)
        with np.load(path, allow_pickle=False) as f:
            if str(f["vocab"]) != VOCAB or int(f["q"]) != 4:
                raise ValueError("Wrong vocabulary or weight range")
            self.window, self.heads, self.depth = (int(f[k]) for k in ("window", "heads", "depth"))
            self.token, self.pos = (torch.as_tensor(f[k], device="cuda") for k in ("token", "pos"))
            self.d = d = self.token.shape[1]
            if (self.window, self.heads, self.depth, d) != (96, 4, 4, 128):
                raise ValueError("Unsupported model geometry")
            shapes = {f"blocks.{i}.{name}": shape for i in range(self.depth)
                      for name, shape in (("qk", (2*d, d)), ("v", (d, d)), ("out", (d, d)),
                                          ("up", (2*d, d)), ("down", (d, 2*d)))}
            shapes["head"] = (len(VOCAB), d)
            for name, shape in shapes.items():
                a, s = f[name+".weight"], f[name+".scale"]
                if (a.dtype != np.int8 or a.shape != shape or a.min() < -4 or a.max() > 4
                        or s.shape != shape[:1] or not np.all(np.isfinite(s) & (s > 0))):
                    raise ValueError("Invalid weights: "+name)
                w = torch.as_tensor(a, device="cuda")
                self.weights[name] = (F.pad(w, (0, 256-w.size(1))), w.float(),
                                      7*w.sum(1, dtype=torch.int32), torch.as_tensor(s, device="cuda"))

    def operator(self, b, k):
        key = (b, k)
        if key not in self.ops:
            self.ops[key] = self.stack.enter_context(Matrix(b, k, 4))
        return self.ops[key]

    def project(self, x, name):
        w, floating, offset, sw = self.weights[name]
        k, m = floating.shape
        x = x.reshape(-1, m)
        positive = name.endswith(".down")
        scale = (x.abs().amax(1, keepdim=True)/(15 if positive else 7)).clamp_min_(1e-7)
        q = (x / scale).round_().clamp_(0 if positive else -7, 15 if positive else 7)
        self.outputs += len(x)*k
        self.projections += 1
        if self.backend == "cuda":
            # The maximum integer sum is 15*4*256, well inside FP32's exact range.
            dots = q @ floating.T
        else:
            b = 1 if len(q) == 1 else self.tile
            op = self.operator(b, k)
            u = (q if positive else q+7).to(torch.uint8)
            u = F.pad(u, (0, 256-m, 0, -len(q) % b))
            pieces = [op(chunk, w) for chunk in u.split(b)]
            y = (pieces[0] if len(pieces) == 1 else torch.cat(pieces))[:len(q)]
            dots = (y if positive else y-offset).float()
            if self.verify:
                self.errors += torch.count_nonzero(dots != q @ floating.T)
        return (dots * scale * sw)

    @torch.no_grad()
    def forward(self, tokens, cache=None):
        """A full causal window or one incremental token with cached keys/values."""
        b, t = tokens.shape
        d, h = self.d, self.heads
        pos = cache[0][0].size(2) if cache else 0
        if t < 1 or pos+t > self.window or (pos and t != 1):
            raise ValueError("Expected one window, or a single token after a prefix")
        x = F.embedding(tokens, self.token) + self.pos[pos:pos+t]
        for i in range(self.depth):
            def lin(a, name):
                return self.project(a, f"blocks.{i}.{name}").reshape(b, t, -1)
            n = norm(x)
            q, k = lin(n, "qk").chunk(2, dim=-1)
            v = lin(n, "v")
            q, k, v = (a.reshape(b, t, h, d//h).transpose(1, 2) for a in (q, k, v))
            if cache is not None:
                if pos:
                    k0, v0 = cache[i]
                    k, v = torch.cat([k0, k], 2), torch.cat([v0, v], 2)
                    cache[i] = (k, v)
                else:
                    cache.append((k, v))
            attention = F.scaled_dot_product_attention(q, k, v, is_causal=(pos == 0))
            x = x + lin(attention.transpose(1, 2).contiguous(), "out")
            x = x + lin(F.relu(lin(norm(x), "up")), "down")
        return self.project(norm(x), "head").reshape(b, t, -1)

    @torch.no_grad()
    def generate(self, prompt, length=96, seed=42, temperature=.8, top_k=10):
        """Sampling and the token feedback loop stay in VRAM until the final string."""
        if not (1 <= length <= 2048 and 0 <= temperature <= 3 and 1 <= top_k <= len(VOCAB)):
            raise ValueError("Invalid length, temperature or top-k")
        rng = torch.Generator(device="cuda").manual_seed(seed)
        prefix = ids(prompt)[:, -self.window:]
        sequence = [prefix]
        cache = []
        x = prefix
        for _ in range(length):
            if cache and cache[0][0].size(2) == self.window:
                # Learned absolute positions require re-encoding. Keep half a
                # window for context; this avoids a 96x cost on every new token.
                cache.clear()
                x = torch.cat(sequence, dim=1)[:, -self.window//2:]
            logits = self.forward(x, cache)[:, -1, :]
            if temperature == 0:
                x = logits.argmax(-1, keepdim=True)
            else:
                vals, ind = torch.topk(logits, top_k)
                # Gumbel-max, avoiding a per-character host synchronization.
                noise = torch.empty_like(vals).exponential_(generator=rng).log_()
                sample = (vals/temperature - noise).argmax(-1, keepdim=True)
                x = ind.gather(1, sample)
            sequence.append(x)
        return torch.cat(sequence[1:], dim=1)

    def check(self):
        for op in self.ops.values():
            op.check()
        if self.verify and int(self.errors.item()):
            raise ArithmeticError(f"{self.errors.item()} projection mismatches")

    def counters(self):
        return dict(projections=self.projections, integer_outputs=self.outputs,
                    checked_outputs=self.outputs if self.verify and self.backend == "nvenc" else 0,
                    submissions=sum(op.calls for op in self.ops.values()),
                    nvenc_dots=sum(op.dots for op in self.ops.values()))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        try:
            if args[0] is None:
                self.check()
        finally:
            self.stack.close()


def delta(model, before):
    return {k: val-before[k] for k, val in model.counters().items()}


def demo(model, prompt, length, seed, temperature, top_k):
    before = model.counters()
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = model.generate(prompt, length, seed, temperature, top_k)
    torch.cuda.synchronize()
    dt = time.perf_counter()-start
    model.check()
    return dict(backend=model.backend, prompt=text(ids(prompt)[:, -model.window:]),
                sample=text(output), seed=seed, temperature=temperature, top_k=top_k,
                characters=length, ms=1000*dt, chars_sec=length/dt, **delta(model, before))


@torch.no_grad()
def baselines(training):
    """Add-one smoothed language models fit solely to training characters."""
    n = len(VOCAB)
    a = torch.as_tensor(training, device="cuda", dtype=torch.long)
    one = torch.bincount(a, minlength=n).double()+1
    two = torch.bincount(a[:-1]*n+a[1:], minlength=n*n).view(n, n).double()+1
    return -(one/one.sum()).log2(), -(two/two.sum(1, keepdim=True)).log2()


@torch.no_grad()
def score(model, data, split, limit, batch):
    """Non-overlapping next-character targets. Never cross a book boundary."""
    with np.load(data, allow_pickle=False) as f:
        one, two = baselines(f["train"])
        books = np.split(f[split], np.cumsum(f[split+"_lengths"])[:-1])
    w = model.window
    for ident, raw in zip(SPLITS[split], books, strict=True):
        # Remove the artificial newline joining books before scoring.
        doc = torch.as_tensor(raw[:-1], device="cuda", dtype=torch.long)
        n = min(len(doc)-1, limit*w) if limit else len(doc)-1
        orig, targets = doc[:n], doc[1:n+1]
        unigram = one[targets].mean().item()
        bigram = two[orig, targets].mean().item()
        x = F.pad(orig, (0, -n % w)).view(-1, w)
        before = model.counters()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        losses, hits = [], []
        for start in range(0, len(x), batch):
            y = targets[start*w:(start+batch)*w]
            logits = model.forward(x[start:start+batch]).flatten(0, 1)[:len(y)]
            losses.append(F.cross_entropy(logits, y, reduction="none").double().sum())
            hits.append((logits.argmax(-1) == y).sum())
        bpc = torch.stack(losses).sum().item()/n/math.log(2)
        top1 = torch.stack(hits).sum().item()/n
        dt = time.perf_counter()-t0
        model.check()
        log(backend=model.backend, split=split, id=ident, targets=n, windows=len(x),
            window=w, bpc=bpc, top1=top1, unigram_bpc=unigram, bigram_bpc=bigram,
            seconds=dt, chars_sec=n/dt, **delta(model, before))


@torch.no_grad()
def compare(model, ref):
    """Independent end-to-end execution, including incremental decoding and rollover."""
    prompt = "the old man opened the door, and "
    x = ids(prompt)
    a, b = model.forward(x), ref.forward(x)
    if not torch.equal(a, b):
        raise ArithmeticError("Causal logits differ")
    cache, gold = [], []
    for i in range(x.size(1)):
        gold.append(ref.forward(x[:, i:i+1], cache))
    diff = (b-torch.cat(gold, 1)).abs().max().item()
    if diff > .001:
        raise ArithmeticError(f"Cached logits diverged: {diff}")
    log(check="full_prefix", logits=a.numel(), errors=0, cached_max_abs=diff)
    for temperature, length in [(0., 24), (.8, 144)]:
        records = []
        for m in (model, ref):
            record = demo(m, prompt, length, 1729, temperature, 10)
            records.append(record)
            log(**record)
        if records[0]["sample"] != records[1]["sample"]:
            raise ArithmeticError("Generated characters differ")
        log(check="generated", temperature=temperature, characters=length, errors=0)


def main(args):
    torch.set_float32_matmul_precision("highest")
    model_path = local(args.model)
    with Transformer(model_path, args.backend, args.verify or args.cmd == "check", args.tile) as model:
        if args.cmd == "score":
            score(model, args.data, args.split, args.limit, args.batch)
        elif args.cmd == "check":
            if args.backend != "nvenc":
                raise ValueError("check requires the hardware backend")
            with Transformer(model_path, "cuda") as ref:
                compare(model, ref)
        else:
            log(**demo(model, args.prompt, args.length, args.seed, args.temperature, args.top_k))
        log(total=model.counters(), flagged=sum(int(op.errors.item()) for op in model.ops.values()),
            mismatches=int(model.errors.item()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("generate", "score", "check"))
    p.add_argument("--model", default="textnet.npz")
    p.add_argument("--backend", choices=("nvenc", "cuda"), default="nvenc")
    p.add_argument("--verify", action="store_true", help="Also check every integer projection with CUDA")
    p.add_argument("--data", type=Path, default=Path("work/books.npz"))
    p.add_argument("--split", choices=("test", "val"), default="test")
    p.add_argument("--limit", type=int, default=0, help="Maximum windows per book (0 = entire book)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--tile", type=int, default=64)
    p.add_argument("--prompt", default="the old man opened the door, and ")
    p.add_argument("--temperature", type=float, default=.8)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--length", type=int, default=144)
    p.add_argument("--seed", type=int, default=1729)
    main(p.parse_args())
