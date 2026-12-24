"""Rotary causal transformer with a signed and a rectified video feature bank."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from folio_video import FolioStem
from growth import readins
from novel import VOCAB, linear


@dataclass(frozen=True)
class Shape:
    width: int = 768
    depth: int = 12
    inner: int = 2048
    window: int = 512
    channels: int = 64
    dropout: float = .015
    banks: int = 1

    def __post_init__(self):
        if self.width not in (256, 512, 768, 1024) or not 1 <= self.depth <= 48 or \
                self.inner%256 or not 256 <= self.inner <= 4096 or self.window not in (256, 512, 1024) or \
                self.channels not in (16, 32, 64, 96) or not 0 <= self.dropout <= .2 or \
                self.banks*256 > self.width:
            raise ValueError("Unexpected transformer shape")
        readins(self.depth, self.banks)


def rotate(a, table):
    sin, cos = table
    x, y = a.chunk(2, -1)
    return torch.cat((x*cos-y*sin, x*sin+y*cos), -1)


class RollingCache:
    """Bounded inference state with optional persistent prefix tokens.

    Store unrotated keys. Each new query sees at most `window` positions:
    the first `sinks` tokens and the nearest `window-sinks` ordinary tokens,
    counting itself. Renumber the retained keys before applying RoPE. Thus
    neither the key rotations nor the position indices drift on long inputs.
    """
    def __init__(self, model, sinks):
        self.window = w = model.window
        if not isinstance(sinks, int) or not 0 <= sinks < w-1:
            raise ValueError("Reserve at least two positions for ordinary tokens")
        self.sinks, self.size, self.seen = sinks, 0, 0
        self.layers = [None]*len(model.blocks)
        self.index = torch.arange(2*w, device=model.table.device)
        # The upper half is needed only for parallel queries spanning an
        # eviction. All unmasked ordinary key-query differences stay below w.
        theta = torch.outer(torch.arange(2*w).float(), 10000.**(-torch.arange(32).float()/32))
        self.table = torch.stack((theta.sin(), theta.cos()))[:, None, None].to(model.table)
        self.table[..., :w, :].copy_(model.table)

    def prepare(self, count, short):
        w, s = self.window, self.sinks
        if not 1 <= count <= w:
            raise ValueError("Split long inputs into pieces of at most one window")
        n, end = self.size, self.size+count
        table = self.table[..., :end, :]
        if short:
            table = table.bfloat16()
        self.key_angles = table.unbind()
        self.prefix_angles = None
        self.mask = None
        if n and count > 1:
            key = self.index[:end]
            pos = self.index[n:end, None]
            self.mask = (key <= pos) & ((key < s) | (pos-key < w-s))
            if s and end > w:
                self.prefix_angles = table.index_select(3, pos[:, 0].clamp_max(w-1)).unbind()
        return table[..., n:end, :].unbind()

    def attention(self, i, q, k, v, table):
        if self.size:
            old_k, old_v = self.layers[i]
            k = torch.cat((old_k, k), 2)
            v = torch.cat((old_v, v), 2)
        w, s = self.window, self.sinks
        if k.size(2) >= w:
            # Keep just the W-1 usable entries for the next prediction.
            def retain(x):
                return torch.cat((x[:, :, :s], x[:, :, -(w-1-s):]), 2)
            self.layers[i] = retain(k), retain(v)
        else:
            self.layers[i] = k, v
        qr, kr = rotate(q, table), rotate(k, self.key_angles)
        if self.prefix_angles is None:
            return F.scaled_dot_product_attention(qr, kr, v, self.mask, is_causal=self.size == 0)
        # In a block straddling eviction, the prefix must stay at positions
        # 0..s-1 for *each* row. Only these s columns need a separate rotation.
        scores = qr @ kr.transpose(-1, -2)
        scores[..., :s] = rotate(q, self.prefix_angles) @ kr[..., :s, :].transpose(-1, -2)
        scores = scores.masked_fill_(~self.mask, -torch.inf)
        return (scores.float()*.125).softmax(-1).to(v.dtype) @ v

    def advance(self, count):
        self.seen += count
        self.size = min(self.seen, self.window-1)


class Layer(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.first = nn.LayerNorm(shape.width, bias=False)
        self.second = nn.LayerNorm(shape.width, bias=False)
        self.qkv = nn.Linear(shape.width, 3*shape.width, bias=False)
        self.out = nn.Linear(shape.width, shape.width, bias=False)
        self.gate = nn.Linear(shape.width, shape.inner*2, bias=False)
        self.down = nn.Linear(shape.inner, shape.width, bias=False)

    def forward(self, x, table, cache, i, pos, proj):
        b, t, d = x.shape
        z = proj(self.first(x), self.qkv.weight)
        q, k, v = z.view(b, t, 3, d//64, 64).permute(2, 0, 3, 1, 4).unbind()
        if isinstance(cache, RollingCache):
            y = cache.attention(i, q, k, v, table)
        else:
            q, k = rotate(q, table), rotate(k, table)
            if cache is not None:
                if pos:
                    old_k, old_v = cache[i]
                    k = torch.cat((old_k, k), 2)
                    v = torch.cat((old_v, v), 2)
                    cache[i] = k, v
                else:
                    cache.append((k, v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(pos == 0))
        x = x+proj(y.transpose(1, 2).contiguous().view(b, t, d), self.out.weight)
        a, b = proj(self.second(x), self.gate.weight).chunk(2, -1)
        return x+proj(F.silu(a)*b, self.down.weight)


class Folio(nn.Module):
    def __init__(self, shape=Shape()):
        super().__init__()
        self.shape = shape
        self.window, self.channels = shape.window, shape.channels*shape.banks
        self.embed = nn.Embedding(VOCAB, shape.width)
        self.codec = nn.Linear(shape.channels, shape.width, bias=False)
        self.blocks = nn.ModuleList(Layer(shape) for _ in range(shape.depth))
        self.norm = nn.LayerNorm(shape.width, bias=False)
        self.bridges = nn.ModuleList(nn.Linear(shape.channels, shape.width, bias=False)
                                     for _ in range(shape.banks-1))
        self.injections = {i:k for k, i in enumerate(readins(shape.depth, shape.banks)) if k}
        for name, p in self.named_parameters():
            if p.ndim != 2:
                continue
            std = .02
            if name.endswith(("out.weight", "down.weight")):
                std /= math.sqrt(2*shape.depth)
            if name == "codec.weight" or name.startswith("bridges."):
                std = .002
            nn.init.normal_(p, std=std)
        theta = torch.outer(torch.arange(shape.window).float(),
                            10000.**(-torch.arange(32).float()/32))
        angles = torch.stack((theta.sin(), theta.cos()))[:, None, None]
        self.register_buffer("table", angles, persistent=False)
        self.register_buffer("short_table", angles.bfloat16(), persistent=False)

    @torch.no_grad()
    def codes(self, ids):
        return (F.embedding(ids, self.embed.weight[:, :256*self.shape.banks]) >= 0).byte()

    def rolling(self, sinks=4):
        return RollingCache(self, sinks)

    def forward(self, ids, features, cache=None, proj=linear, head=linear, *, hidden=False):
        rolling = isinstance(cache, RollingCache)
        t = ids.size(1)
        if rolling:
            if self.training or torch.is_grad_enabled():
                raise ValueError("Rolling caches are for inference only")
            pos = cache.size
            table = cache.prepare(t, torch.is_autocast_enabled("cuda"))
        else:
            pos = cache[0][0].size(2) if cache else 0
            if pos+t > self.window or (pos and t != 1):
                raise ValueError("Context overflow or invalid cache")
            table = (self.short_table if torch.is_autocast_enabled("cuda") else self.table)
            table = table[:, :, :, pos:pos+t].unbind()
        x = self.embed(ids)
        if self.training and self.shape.dropout:
            x = x*(torch.rand((*ids.shape, 1), device=ids.device) >= self.shape.dropout)
        banks = features.split(self.shape.channels, -1) if self.injections else (features,)
        x = x+proj(banks[0], self.codec.weight)
        for i, layer in enumerate(self.blocks):
            if i in self.injections:
                k = self.injections[i]
                x = x+proj(banks[k], self.bridges[k-1].weight)
            x = layer(x, table, cache, i, pos, proj)
        if rolling:
            cache.advance(t)
        x = self.norm(x[:, -1:] if cache is not None and not hidden else x)
        if hidden:
            return x
        return head(x, self.embed.weight)


def export(path, model, stem, step, tokenizer, tokens, validation):
    state = {k:p.detach().half().cpu().numpy() for k, p in model.state_dict().items()}
    state.update(arch="folio", shape=json.dumps(asdict(model.shape)), step=step,
                 stem=stem.w.cpu().numpy(), validation=validation, tokens=tokens,
                 tokenizer=hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **state)
    tmp.replace(path)


def restore(path, tokenizer, video, *, device="cuda"):
    with np.load(path, allow_pickle=False) as f:
        if str(f["arch"]) != "folio" or str(f["tokenizer"]) != hashlib.sha256(tokenizer.read_bytes()).hexdigest():
            raise ValueError("Incompatible checkpoint or tokenizer")
        model = Folio(Shape(**json.loads(str(f["shape"]))))
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()}, strict=True)
        w = f["stem"]
        if w.shape != (model.channels, 256) or w.dtype != np.int8 or np.max(np.abs(w.astype(np.int16))) > 4:
            raise ValueError("Incompatible NVENC weights")
        stem = FolioStem(video, weight=torch.tensor(w, device=device), banks=model.shape.banks)
    return model.to(device).eval(), stem
