"""Causal next-token memory with learned H.264/HEVC/AV1 features.

At time i the base transformer predicts y[i]. The key from state j may
contribute probability to y[j] only for j < i. A streaming session holds
the newest key separately until the next actual input arrives. The last
few hidden-state codes are mixed on AV1; the longer memory is a CUDA
attention distribution over previously observed tokens.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from folio_video import FolioStem


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Chapter:
    """Video projection matrices with an optional word-conditional attention bias."""
    def __init__(self, video, width, capacity=1024, *, weight=None, scalar=None, rarity=None,
                 neighborhood=False, disjoint=False):
        if width not in (512, 768) or capacity not in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
            raise ValueError("Unsupported memory geometry")
        self.banks, self.capacity = width//256, capacity
        self.stem = FolioStem(video, 64, weight=weight, banks=self.banks)
        self.video = video
        self.rarity = rarity
        self.neighborhood = neighborhood or disjoint
        self.disjoint = disjoint
        if self.neighborhood and rarity is None:
            raise ValueError("Local word matches require a frequency prior")
        # Temperature, distance penalty, immediate-neighbor penalty, bias,
        # hidden gate, uncertainty, memory size and best-match evidence.
        if scalar is None:
            scalar = torch.tensor([10., .24, -.4, -2.65, .9, .15, .10, .35], device="cuda")
            if rarity is not None:
                scalar = torch.cat((scalar, scalar.new_tensor([.45, .5, .25])))
            if self.neighborhood:
                scalar = torch.cat((scalar, scalar.new_tensor([.5, .2, .15])))
        self.scalar = scalar

    def reference(self):
        return Chapter(None, self.banks*256, self.capacity, weight=self.stem.w,
                       scalar=self.scalar.detach(), rarity=self.rarity, neighborhood=self.neighborhood,
                       disjoint=self.disjoint)

    def session(self):
        return Session(self)

    @staticmethod
    def bits(h):
        return (h >= 0).byte()

    def project(self, feat):
        f = feat.unflatten(-1, (self.banks, 64))
        # Reserve eight features in each bank for the gate. The other 56
        # form a common normalized representation for queries and keys.
        key = torch.cat([f[..., :28], f[..., 32:60]-.135], -1).flatten(-2)
        gate = (f[..., 28:32].sum((-1, -2)) + (f[..., 60:64]-.135).sum((-1, -2)))
        return F.normalize(key, dim=-1, eps=1.e-6), gate/(self.banks*8)**.5

    def match_bias(self, seen, pos, start, m):
        """Compare six prompt words with the neighborhoods of earlier entries.

        Key j predicts the word at j+1. Its left context ends at j and its
        right context starts at j+2. A right neighbor becomes eligible only
        after that word has arrived, regardless of the layout of the batch.
        """
        p = self.scalar
        hits = 0
        for t in range(6):
            token = seen[:, (pos-t).clamp_min(0)]
            strength = ((self.rarity[token]-4)*.25).clamp(0, 2)
            strength = strength*((pos >= t) & (token > 3))*(.8**t)
            hits = hits+(token[:, :, None] == seen[:, None, :])*strength[:, :, None]
        # Optionally exclude the six query words themselves. Otherwise a
        # nearby entry receives credit for the very same occurrence twice.
        limit = pos-6 if self.disjoint else pos
        blocked = torch.arange(seen.size(1), device=seen.device) > limit[:, None]
        hits = F.pad(hits.masked_fill(blocked, 0.), (5, 7))
        offset = start+5
        left = sum(hits[:, :, offset-t:offset-t+m]*(.8**t) for t in range(6))
        right = sum(hits[:, :, offset+t+2:offset+t+2+m]*(.8**t) for t in range(6))
        same = seen[:, pos, None] == seen[:, None, start:start+m]
        return p[11]*left.clamp_max(3)+p[12]*right.clamp_max(3)+p[13]*same

    def distribution(self, query, keys, signal, uncertainty, distances, *, labels=None, logits=None, context=None):
        # Distances are strictly positive for observed labels. Keep zero
        # and negative positions masked even when a target is repeated.
        p = self.scalar
        keep = (distances > 0) & (distances <= self.capacity)
        valid = keep.any(-1)
        sim = query @ keys.transpose(-2, -1)
        log_dist = distances.clamp_min(1).float().log()
        score = sim*p[0].clamp(1, 40)-log_dist*p[1].clamp(-.5, 2)+(distances == 1)*p[2]
        score = score.masked_fill(~keep, -1.e4)
        gain = 0
        if self.rarity is not None:
            if labels is None or logits is None or logits.shape[:2] != query.shape[:2]:
                raise ValueError("Conditional retrieval needs the base predictions for each query")
            # Only words in observed memory entries may influence attention.
            # In a teacher-forced batch the buffer also has future entries:
            # mask those out *before* any normalization or gate computation.
            vocab = labels[:, None].expand(-1, query.size(1), -1)
            conditional = logits.gather(2, vocab).float()-logits.float().logsumexp(-1, keepdim=True)
            bias = p[8]*(conditional.clamp(-30, 0)+6)+p[9]*(self.rarity[labels][:, None]-6)
            if self.neighborhood:
                bias = bias+self.match_bias(*context, keys.size(1))
            adjusted = (score+bias).masked_fill(~keep, -1.e4)
            gain = p[10]*(adjusted.logsumexp(-1)-score.logsumexp(-1))
            score = adjusted
        prob = score.softmax(-1)*keep
        size = (keep.sum(-1).float().clamp_min(1)/256).log()
        evidence = (sim.masked_fill(~keep, -1).amax(-1)-.5)*4
        g = (p[3]+p[4]*signal+p[5]*(uncertainty-2)+p[6]*size+p[7]*evidence+gain).sigmoid()
        return prob, g.clamp(max=.9)*valid

    def teacher(self, feat, y, base_loss, uncertainty, past=None, *, logits=None, indices=None, ids=None,
                diagnostics=None):
        """Return query losses and the next buffer. Subsampling never drops keys."""
        q, signal = self.project(feat)
        k, labels = q, y
        if past is not None:
            k = torch.cat((past[0], k), 1)
            labels = torch.cat((past[1], y), 1)
        m, n = k.size(1), q.size(1)
        next_past = k[:, -self.capacity:], labels[:, -self.capacity:]
        pos = torch.arange(m-n, m, device=y.device)
        if indices is not None:
            q, signal, y = (a.index_select(1, indices) for a in (q, signal, y))
            pos = pos.index_select(0, indices)
        dist = pos[:, None]-torch.arange(m, device=y.device)
        context = None
        if self.neighborhood:
            if ids is None or ids.shape != feat.shape[:2]:
                raise ValueError("Expected original input tokens for each memory key")
            seen = ids if past is None else torch.cat((past[2], ids), 1)
            offset = seen.size(1)-m
            context = seen, pos+offset, offset
            next_past += (seen[:, -(self.capacity+5):],)
        prob, gate = self.distribution(q, k, signal, uncertainty, dist, labels=labels, logits=logits, context=context)
        copied = (prob*(y[:, :, None] == labels[:, None, :])).sum(-1)
        direct = torch.log1p(-gate)-base_loss
        loss = -torch.logaddexp(direct, (copied*gate).clamp_min(1e-35).log())
        if diagnostics is not None:
            # Independent reduction of all entries into vocabulary space,
            # as used when the next token is unknown during generation.
            combined = logits.softmax(-1)*(1-gate[:, :, None])
            combined.scatter_add_(2, labels[:, None, :].expand_as(prob), prob*gate[:, :, None])
            observed = combined.gather(-1, y[:, :, None]).squeeze(-1).clamp_min(1.e-35)
            diagnostics.update(base=logits.argmax(-1), prediction=combined.argmax(-1),
                               error=(observed.log()+loss).abs())
        return loss, gate, next_past

    def export(self, path, base_hash, step, nll):
        tmp = path.with_suffix(".tmp.npz")
        info = {"arch":"chapter1"} if self.rarity is None else {"arch":"chapter2", "rarity":self.rarity.cpu().numpy()}
        if self.neighborhood:
            info["arch"] = "chapter4" if self.disjoint else "chapter3"
        np.savez(tmp, base=base_hash, step=step, nll=nll, capacity=self.capacity,
                 weight=self.stem.w.cpu().numpy(), scalar=self.scalar.detach().cpu().numpy(), **info)
        tmp.replace(path)

    @staticmethod
    def restore(path, base, video, width):
        with np.load(path, allow_pickle=False) as f:
            version = str(f["arch"])
            sizes = {"chapter1":8, "chapter2":11, "chapter3":14, "chapter4":14}
            if version not in sizes or str(f["base"]) != digest(base):
                raise ValueError("The memory and transformer checkpoints differ")
            rarity = None
            if version != "chapter1":
                r = f["rarity"]
                if r.shape != (8192,) or r.dtype != np.float32 or not np.isfinite(r).all() \
                        or r.min() < 0 or r.max() > 30:
                    raise ValueError("Invalid word frequencies")
                rarity = torch.tensor(r, device="cuda")
            w, p = f["weight"], f["scalar"]
            if w.dtype != np.int8 or w.shape != (width//256*64, 256) or np.abs(w.astype(np.int16)).max() > 4 \
                    or p.dtype != np.float32 or p.shape != (sizes[version],) \
                    or not np.isfinite(p).all():
                raise ValueError("Invalid memory coefficients")
            return Chapter(video, width, int(f["capacity"]), weight=torch.tensor(w, device="cuda"),
                           scalar=torch.tensor(p, device="cuda"), rarity=rarity,
                           neighborhood=version == "chapter3", disjoint=version == "chapter4")


def uncertainty(logits):
    return logits.logsumexp(-1)-logits.amax(-1)


class Session:
    """One stream. Store each observed (key, next token) exactly once."""
    def __init__(self, memory):
        self.memory = memory
        self.hist = self.pending = self.keys = self.labels = None
        self.last_gate = None
        self.seen = None

    @torch.no_grad()
    def observe(self, ids, h, *, replayed=False):
        mem = self.memory
        if self.hist is None:
            self.hist = torch.zeros((len(ids), mem.stem.history, mem.stem.channels),
                                    device=h.device, dtype=torch.int32)
        elif replayed:
            # A full base-model cache forced a half-window re-encode. All
            # earlier tokens already contributed to this session's memory.
            ids, h = ids[:, -1:], h[:, -1:]
        feat, self.hist = mem.stem.forward(mem.bits(h), self.hist)
        k, signal = mem.project(feat)
        q = k[:, -1:]
        if self.pending is None:
            keys, labels = k[:, :-1], ids[:, 1:]
        else:
            keys = torch.cat((self.keys, self.pending, k[:, :-1]), 1)
            labels = torch.cat((self.labels, ids), 1)
        self.keys = keys[:, -mem.capacity:]
        self.labels = labels[:, -mem.capacity:]
        if mem.neighborhood:
            words = ids if self.seen is None else torch.cat((self.seen, ids), 1)
            self.seen = words[:, -(mem.capacity+6):]
        self.pending = q
        return q, signal[:, -1:]

    @torch.no_grad()
    def combine(self, ids, h, logits, *, replayed=False):
        q, signal = self.observe(ids, h, replayed=replayed)
        if not self.labels.size(1):
            self.last_gate = logits.new_zeros((len(ids), 1))
            return logits
        dist = torch.arange(self.labels.size(1), 0, -1, device=h.device)[None]
        context = None
        if self.memory.neighborhood:
            last = self.seen.size(1)-1
            context = self.seen, dist.new_full((1,), last), last-self.labels.size(1)
        weights, gate = self.memory.distribution(q, self.keys, signal, uncertainty(logits)[:, None], dist,
                                                 labels=self.labels, logits=logits[:, None], context=context)
        self.last_gate = gate
        # Labels can repeat. This scatter is the CUDA reduction from memory
        # positions to a distribution over vocabulary items.
        result = (1-gate)*logits.softmax(-1)
        result.scatter_add_(1, self.labels, weights[:, 0]*gate)
        return result.clamp_min(1.e-35).log()
