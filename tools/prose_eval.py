"""Subword inference, held-out scoring, video ablations, and exact replay checks."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import sentencepiece as sp
import torch
import torch.nn.functional as F

from codec import local
from book_windows import audit, chunks
from novel import CHANNELS, WINDOW, VOCAB, continuation, dataset, linear, log, restore, sample, software_stem
from video_linear import Linear
from video_train import Video


class Reference:
    """Independent FP32 CUDA implementation of the integer temporal branch."""
    def __init__(self, w):
        self.w = w.float()

    def forward(self, bits, history=None):
        if history is None:
            return software_stem(bits, self.w)
        z = ((bits.float()*2-1) @ self.w.T).clamp(-127, 127)
        v = torch.cat((history.float(), z), 1)
        return torch.floor((v[:, :-2]+v[:, 1:-1]+2*z+2)/4)/32, v[:, -2:]

    def ablations(self, bits):
        now = ((2*bits.float()-1) @ self.w.T).clamp(-127, 127)
        return {"no_history": torch.floor((2*now+2)/4)/32}


def diff(now, prev):
    return {k: v-prev.get(k, 0) for k, v in now.items()}


class Story:
    """One model, with selectable implementations of the same functions.

    hybrid: NVENC/AV1 branch + CUDA transformer
    video:  NVENC/AV1 branch + NVENC for all dense projections
    quant:  CUDA emulation of the video path's integer quantization
    cuda:   CUDA reference for hybrid mode
    """
    def __init__(self, stack, path, vocab, mode="hybrid", verify=False, adaptation=None, parallel=True,
                 *, groups=6, bits=8, tight=False, native=False, memory=None):
        self.mode = mode
        self.tok = sp.SentencePieceProcessor(model_file=str(vocab))
        if self.tok.get_piece_size() != VOCAB:
            raise ValueError("Unsupported tokenizer")
        with np.load(path, allow_pickle=False) as f:
            self.arch = str(f["arch"]) if "arch" in f else "novel"
            self.step = int(f["step"])
        loader, engine = restore, Video
        if self.arch == "folio":
            from folio import restore as loader
            from folio_video import Pair as engine
        elif self.arch != "novel":
            raise ValueError("Unknown model type")
        if memory:
            from folio_video import Pair as engine
        self.video = engine(stack, verify, inference=True) if mode in ("hybrid", "video") else None
        self.model, stem = loader(path, vocab, self.video)
        self.proj = (Linear(self.video, verify, parallel, groups=groups, bits=bits, tight=tight, native=native)
                     if mode in ("video", "quant") else linear)
        if adaptation:
            if self.proj is linear:
                raise ValueError("The adaptation requires video or quant mode")
            self.proj.adapt(self.model, stem, path, adaptation)
        self.ref = stem.reference() if self.arch == "folio" else Reference(stem.w)
        self.stem = stem if self.video else self.ref
        self.memory = None
        if memory:
            from chapter import Chapter
            self.memory = Chapter.restore(memory, path, self.video, self.model.embed.weight.size(1))
            if self.video and mode == "video":
                self.video.fixed_rows = 8

    def stats(self):
        out = self.video.stats() if self.video else {}
        if self.proj is not linear:
            out.update(self.proj.stats())
        return out

    def check(self):
        if self.video:
            self.video.check()
        if self.proj is not linear:
            self.proj.check()

    def reference_linear(self):
        if self.proj is linear:
            return linear
        reference = Linear(bits=self.proj.bits)
        reference.overrides = self.proj.overrides
        return reference

    @torch.no_grad()
    def generate(self, prompt, length=72, seed=118, temperature=.77, repetition=0., compare=False,
                 *, on_chunk=None, phrase=0., sinks=None):
        before = self.stats()
        prompt = prompt.rstrip(" \t")
        args = (self.tok, prompt, length, temperature, seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        first_ms = None
        def send(count, text):
            nonlocal first_ms
            elapsed = (time.perf_counter()-start)*1000
            if first_ms is None:
                first_ms = elapsed
            progress = diff(self.stats(), before)
            on_chunk(dict(event="partial", text=text, count=count, elapsed_ms=elapsed,
                          nvenc_dots=progress.get("nvenc_forward_dots", 0)+progress.get("linear_nvenc_dots", 0),
                          av1=progress.get("nvdec_frames", 0), hevc=progress.get("hevc_frames", 0)))
        details = {}
        ids = sample(self.model, self.stem, *args, self.proj, self.proj, details=details,
                     return_ids=True, repetition=repetition, phrase=phrase, emit=send if on_chunk else None,
                     chunk_size=1 if self.mode == "video" else 8, memory=self.memory, sinks=sinks)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        self.check()
        if compare:
            reference = self.reference_linear()
            gold = sample(self.model, self.ref, *args, reference, reference,
                          return_ids=True, repetition=repetition, phrase=phrase,
                          memory=self.memory.reference() if self.memory is not None else None, sinks=sinks)
            if ids != gold:
                raise ArithmeticError("Hardware and software generated different token IDs")
        text = continuation(self.tok, ids)
        stats = diff(self.stats(), before)
        return dict(backend="nvenc" if self.video else "cuda", mode=self.mode, step=self.step,
                    architecture=self.arch, context=self.model.window,
                    memory=self.memory.capacity if self.memory is not None else 0,
                    prompt=prompt, sample=text, tokens=length, characters=len(text), temperature=temperature,
                    seed=seed, top_k=40, top_p=.95, repetition=repetition, phrase=phrase if temperature else 0.,
                    ms=elapsed*1000,
                    first_token_ms=first_ms,
                    tokens_sec=length/elapsed, checked_tokens=length if compare else 0,
                    nvenc_dots=stats.get("nvenc_forward_dots", 0)+stats.get("linear_nvenc_dots", 0),
                    **details, **stats)


@torch.no_grad()
def check_cache(s):
    x = torch.tensor([s.tok.encode("I opened the window. There was a light upon the water.")],
                     device="cuda")
    bits = s.model.codes(x)
    all_features = s.stem.forward(bits)
    if not torch.equal(all_features, s.ref.forward(bits)):
        raise ArithmeticError("Temporal features differ")
    history = torch.zeros((1, getattr(s.stem, "history", 2), s.model.channels), device="cuda", dtype=torch.int32)
    cache, out = [], []
    for i in range(x.size(1)):
        a, history = s.stem.forward(bits[:, i:i+1], history)
        if not torch.equal(a, all_features[:, i:i+1]):
            raise ArithmeticError("Cached video features differ")
        out.append(s.model(x[:, i:i+1], a, cache))
    logits = s.model(x, all_features)
    err = (torch.cat(out, dim=1)-logits).abs().max().item()
    if err > .002:
        raise ArithmeticError(f"Cached logits differ, maximum error {err}")
    s.check()
    log(check="cache", tokens=x.numel(), logits=logits.numel(), feature_errors=0, max_abs=err)


def summarize(row, stats, tokens, chars):
    nll, hits, zero_nll, disagreements, unfiltered_nll, *other = stats
    result = dict(**row, targets=tokens, nll=nll/tokens, perplexity=math.exp(nll/tokens),
                  top1=hits/tokens, no_stem_nll=zero_nll/tokens,
                  no_history_nll=unfiltered_nll/tokens, changed_top1=int(disagreements))
    if other:
        result["no_relu_nll"] = other[0]/tokens
    if chars:
        result.update(characters=chars, bpc=nll/(math.log(2)*chars))
    log(**result)


@torch.no_grad()
def score(s, args):
    # Start each book with BOS. Predict all text, excluding artificial EOS and
    # padding. Each target occurs once. Reset context every `window` positions.
    window = args.window or s.model.window
    if not 1 <= window <= s.model.window:
        raise ValueError("Bad evaluation context")
    rows = json.loads((args.data/"index.json").read_text())
    rows = sorted((r for r in rows if r["split"] == args.split), key=lambda r: r["offset"])
    if not rows or args.limit < 0 or args.batch <= 0:
        raise ValueError("Bad evaluation split or batch size")
    raw = dataset(args.data, args.split)
    quant = s.reference_linear() if s.mode == "video" else None
    total = np.zeros(6 if s.arch == "folio" else 5)
    shared = audit(args.data, rows, args.strict)
    count = chars = excluded = 0
    for book in rows:
        pos = book["offset"]
        seq = raw[pos:pos+book["tokens"]].long()
        if seq[0].item() != 1 or seq[-1].item() != 2:
            raise ValueError("Inconsistent book boundaries")
        n = len(seq)-2
        if args.limit:
            n = min(n, args.limit*window)
        x = F.pad(seq[:n], (0, -n % window), value=3).view(-1, window)
        targets = seq[1:n+1]
        dropped = 0
        if shared:
            # Drop the whole context if it contains a matching sequence in
            # either input or targets. A boundary token occurs in both.
            parts = chunks(n, window, shared[book["id"]])
            keep = [i//window for start_at, length in parts for i in range(start_at, start_at+length, window)]
            idx = torch.tensor(keep, device="cuda", dtype=torch.long)
            x = x.index_select(0, idx)
            valid = sum(min(n-j*window, window) for j in keep)
            targets = F.pad(targets, (0, -n%window), value=3).view(-1, window).index_select(0, idx)
            targets = targets.flatten()[:valid]
            dropped = n-valid
            excluded += dropped
            n = valid
            if not n:
                raise ValueError("No targets remain after excluding shared passages")
        statistics = torch.zeros(len(total), device="cuda", dtype=torch.float64)
        reference_errors = torch.zeros((), device="cuda", dtype=torch.int64)
        before = s.stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for j in range(0, len(x), args.batch):
            u = x[j:j+args.batch]
            y = targets[j*window:(j+len(u))*window]
            bits = s.model.codes(u)
            feature = s.stem.forward(bits)
            reference_errors += torch.count_nonzero(feature != s.ref.forward(bits))
            ablated = s.ref.ablations(bits)
            for which, a in enumerate((feature, torch.zeros_like(feature), *ablated.values())):
                # For ablations of the large all-video model, use the equivalent
                # quantized CUDA linear so the extra controls finish promptly.
                p = s.proj if which == 0 or s.mode != "video" else quant
                logits = s.model(u, a, proj=p, head=p).flatten(0, 1)[:len(y)]
                statistics[(0, 2, 4, 5)[which]] += F.cross_entropy(logits, y, reduction="none").double().sum()
                if which == 0:
                    prediction = logits.argmax(1)
                    statistics[1] += (prediction == y).sum()
                elif which == 1:
                    statistics[3] += (prediction != logits.argmax(1)).sum()
                del logits
        s.check()
        if reference_errors.item():
            raise ArithmeticError(f"{reference_errors.item()} incorrect temporal features")
        d = statistics.cpu().numpy()
        elapsed = time.perf_counter()-start
        total += d
        count += n
        chars += book["characters"]
        summarize(dict(id=book["id"], title=book["title"], split=args.split, mode=s.mode, excluded=dropped,
                       seconds=elapsed, feature_errors=0, **diff(s.stats(), before)),
                  d, n, 0 if args.limit or shared else book["characters"])
    summarize(dict(split=args.split, mode=s.mode, step=s.step, books=len(rows), window=window, summary=True,
                   excluded=excluded, strict=bool(shared)), total, count, 0 if args.limit or shared else chars)


def main(args):
    torch.set_float32_matmul_precision("highest")
    if args.memory and args.cmd == "score":
        raise ValueError("Use train_chapter.py score to measure memory across context resets")
    path = local(args.model)
    with ExitStack() as stack:
        s = Story(stack, path, local(args.vocab), args.mode, args.verify or args.cmd == "check",
                  local(args.adapt) if args.adapt else None, not args.serial,
                  groups=args.groups, bits=args.bits, tight=args.tight, native=args.native,
                  memory=local(args.memory) if args.memory else None)
        log(model=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), mode=args.mode,
            step=s.step, window=s.model.window, architecture=s.arch, vocabulary=VOCAB, verify=bool(s.video and s.video.verify),
            adaptation=args.adapt, dual_projection_queues=args.mode == "video" and not args.serial,
            activation_bits=args.bits if args.mode in ("quant", "video") else None,
            groups=args.groups if args.mode == "video" and not args.serial else None, tight=args.tight,
            native=args.native, memory=args.memory)
        if args.cmd == "score":
            score(s, args)
        else:
            if args.cmd == "check":
                check_cache(s)
            log(**s.generate(args.prompt, args.length, args.seed, args.temperature, args.repetition,
                             compare=args.cmd == "check", phrase=args.phrase))
        s.check()
        log(total=s.stats(), checked=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("score", "check", "generate"))
    p.add_argument("--mode", choices=("hybrid", "video", "quant", "cuda"), default="hybrid")
    p.add_argument("--model", default="novel.npz")
    p.add_argument("--adapt", help="Full-step overlay from full_step.py for the video or quant path")
    p.add_argument("--memory", help="Learned next-token memory for this exact model")
    p.add_argument("--vocab", default="prose.model")
    p.add_argument("--data", type=Path, default=Path("work/prose"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--serial", action="store_true", help="Use one NVENC queue for both weight digits")
    p.add_argument("--groups", type=int, default=6)
    p.add_argument("--bits", type=int, choices=range(4, 9), default=8)
    p.add_argument("--tight", action="store_true", help="Size the prefill session to the input")
    p.add_argument("--native", action="store_true", help="Queue the complete projection in one native call")
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--limit", type=int, default=0, help="Maximum windows per book; 0 means all")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--window", type=int, help="Context for scoring (default: training context)")
    p.add_argument("--strict", action="store_true", help="Exclude windows touching any 32-token training match")
    p.add_argument("--prompt", default="When the door opened, I saw")
    p.add_argument("--length", type=int, default=72)
    p.add_argument("--seed", type=int, default=118)
    p.add_argument("--temperature", type=float, default=.77)
    p.add_argument("--repetition", type=float, default=0.)
    p.add_argument("--phrase", type=float, default=0., help="Soft penalty for repeated trigrams and four-grams")
    main(p.parse_args())
