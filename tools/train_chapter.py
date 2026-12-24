"""Train and score the video memory on frozen subword models, entirely on Tower."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from book_windows import audit, chunks
from chapter import Chapter, digest, uncertainty
from codec import local
from folio_video import Pair, TensorOps
from novel import VOCAB, dataset, log
from prose_eval import Story


@torch.no_grad()
def frozen(s, batch, bf16=False, *, conditional=False, indices=None):
    n, t = batch.size(0), batch.size(1)-1
    w = s.model.window
    if t%w:
        raise ValueError("Use whole transformer windows")
    ids = batch[:, :-1].reshape(-1, w)
    y = batch[:, 1:]
    states = []
    for block in ids.split(4096//w):
        feat = s.stem.forward(s.model.codes(block))
        with torch.autocast("cuda", enabled=bf16, dtype=torch.bfloat16):
            states.append(s.model(block, feat, proj=s.proj, hidden=True))
    with torch.autocast("cuda", enabled=bf16, dtype=torch.bfloat16):
        h = torch.cat(states).view(n, t, -1)
        selected = h if indices is None else h.index_select(1, indices)
        scores = s.proj(selected, s.model.embed.weight).float()
    target = y if indices is None else y.index_select(1, indices)
    loss = F.cross_entropy(scores.flatten(0, 1), target.flatten(), reduction="none").view_as(target)
    return Chapter.bits(h), y, loss, uncertainty(scores), scores if conditional else None, indices, batch[:, :-1]


def train_data(data, args):
    shard = 0 if (data/"train-00.bin").is_file() else None
    source = "train-00" if shard == 0 else "train"
    rows = [r for r in json.loads((data/"index.json").read_text()) if r["split"] == "train"
            and r.get("shard") == shard and r["tokens"] >= args.length+2]
    raw = dataset(data, source)
    starts = torch.tensor([r["offset"] for r in rows], device="cuda")
    counts = torch.tensor([r["tokens"]-args.length-1 for r in rows], device="cuda")
    if not len(rows) or int((starts+counts).max())+args.length >= len(raw):
        raise ArithmeticError("Unusable shard")
    rng = torch.Generator(device="cuda").manual_seed(args.seed+37)
    offsets = torch.arange(args.length+1, device="cuda")
    def batch():
        j = torch.randint(len(starts), (args.batch,), device="cuda", generator=rng)
        loc = starts[j]+(torch.rand((args.batch,), device="cuda", generator=rng)*counts[j]).long()
        return raw[loc[:, None]+offsets].long()
    rarity = None
    if args.conditional:
        # A deterministic, smoothed unigram prior from this training shard.
        # Count on the device without a second full copy of the stream.
        counts_word = torch.ones(VOCAB, dtype=torch.long, device="cuda")
        for part in raw.split(4*1024*1024):
            counts_word += torch.bincount(part.long(), minlength=VOCAB)
        rarity = (counts_word.sum().double().log()-counts_word.double().log()).float()
    return batch, len(rows), source, rarity


def queries(length, count, *, random=False):
    if not count or count == length:
        return None
    if not 0 < count < length or length%count:
        raise ValueError("Use an evenly dividing query count")
    stride = length//count
    pos = torch.arange(0, length, stride, device="cuda")
    shift = torch.randint_like(pos, stride) if random else torch.arange(count, device="cuda")%stride
    return pos+shift


@torch.no_grad()
def panel(data, s, length, conditional, count):
    rows = sorted((r for r in json.loads((data/"index.json").read_text()) if r["split"] == "val"),
                  key=lambda r:r["offset"])
    valid = dataset(data, "val")
    values = []
    selection = queries(length, count)
    for row in rows:
        starts = torch.linspace(0, (row["tokens"]-2)//length-1, 4, device="cuda").round().long()
        u = row["offset"]+starts*length
        for i in u.split(2):
            batch = valid[i[:, None]+torch.arange(length+1, device="cuda")].long()
            values.append(frozen(s, batch, conditional=conditional, indices=selection))
    return values


@torch.no_grad()
def validation(mem, values):
    scores = []
    for bits, y, base, u, logits, idx, ids in values:
        features = mem.stem.forward(bits)
        if not torch.equal(features, mem.stem.reference().forward(bits)):
            raise ArithmeticError("Memory projection differs from CUDA")
        loss, g, _ = mem.teacher(features, y, base, u, logits=logits, indices=idx, ids=ids)
        scores.append(torch.stack((base.mean(), loss.mean(), g.mean())))
    mem.video.check()
    base, nll, gate = torch.stack(scores).mean(0).tolist()
    if not math.isfinite(base+nll+gate):
        raise ArithmeticError("Non-finite memory loss")
    return dict(base=base, nll=nll, delta=nll-base, mean_gate=gate)


def train(args, story, video, sha):
    frozen_model = story.model.requires_grad_(False).eval()
    sample, books, source, rarity = train_data(args.data, args)
    mem = Chapter(video, frozen_model.embed.weight.size(1), args.capacity, rarity=rarity,
                  neighborhood=args.neighborhood, disjoint=args.disjoint)
    mem.scalar.requires_grad_()
    opt = torch.optim.Adam([mem.scalar], lr=.018)
    values = panel(args.data, story, args.length, args.conditional, args.queries)
    story.check()
    log(stage="init", steps=args.steps, seed=args.seed, source=source, books=books, channels=mem.stem.channels,
        training_batch=args.batch, training_length=args.length, video_lr=args.lr, scalar_lr=.018,
        scalar=mem.scalar.tolist(), capacity=args.capacity, verification_interval=args.interval,
        conditional=args.conditional, neighborhood=args.neighborhood, disjoint=args.disjoint,
        queries=args.queries or args.length,
        validation_targets=sum(v[2].numel() for v in values), valid=validation(mem, values))
    best, avg, t0 = 100., [], time.perf_counter()
    for step in range(1, args.steps+1):
        check = step in (1, 2, args.steps) or step%args.interval == 0
        video.verify = check
        if story.video is not None:
            story.video.verify = check
        batch = sample()
        idx = queries(args.length, args.queries, random=True)
        codes, y, base, u, logits, _, ids = frozen(story, batch, bf16=True, conditional=args.conditional, indices=idx)
        features, mask = mem.stem.forward(codes, save=True)
        features.requires_grad_()
        opt.zero_grad(set_to_none=True)
        loss, _, _ = mem.teacher(features, y, base, u, logits=logits, indices=idx, ids=ids)
        target = loss.mean()
        avg.append(target.detach()-base.mean())
        target.backward()
        if not args.scalars_only:
            gradient = mem.stem.gradient(codes, features.grad, mask)
            rate = args.lr*(.2+.8*math.cos(.5*math.pi*step/args.steps)**2)
            mem.stem.update(gradient, rate)
        opt.step()
        if check:
            story.check()
            valid = validation(mem, values)
            if valid["nll"] < best:
                best = valid["nll"]
                if args.out:
                    mem.export(args.out, sha, step, best)
            log(stage="step", step=step, train_delta=torch.stack(avg).mean().item(), valid=valid, best=best,
                scalar=mem.scalar.tolist(), seconds=time.perf_counter()-t0,
                 tokens=step*batch.size(0)*(batch.size(1)-1), training_targets=step*base.numel(),
                changed=int((mem.stem.opt.initial != mem.stem.opt.master).sum()),
                errors=int(video.errors.item()), **video.stats())
            avg.clear()
    log(stage="done", best=best, base_stats=story.stats(), video_stats=video.stats(),
        peak_MiB=torch.cuda.max_memory_allocated()/2**20, errors=int(video.errors.item()))


@torch.no_grad()
def score(args, story, video, base):
    mem = Chapter.restore(args.memory, base, video, story.model.embed.weight.size(1))
    control = mem.reference()
    rows = sorted((r for r in json.loads((args.data/"index.json").read_text()) if r["split"] == args.split),
                  key=lambda r:r["offset"])
    raw = dataset(args.data, args.split)
    total = torch.zeros(8, dtype=torch.float64, device="cuda")
    covered = audit(args.data, rows, args.strict)
    excluded = 0
    worst = torch.zeros((), dtype=torch.float32, device="cuda")
    for r in rows:
        targets = r["tokens"]-2
        seq = raw[r["offset"]:r["offset"]+targets+1].long()
        if int(seq[0]) != 1 or len(seq) != targets+1:
            raise ArithmeticError("Bad book boundary")
        errors = torch.zeros((), device="cuda", dtype=torch.long)
        stats = torch.zeros_like(total)
        parts = chunks(targets, story.model.window, covered.get(r["id"], ()))
        omitted = targets-sum(count for _, count in parts)
        if not parts:
            raise ArithmeticError("No non-overlapping contexts remain")
        excluded += omitted
        for start, count in parts:
            # Reset the retrieval memory too. A discarded context must have
            # no route back into the model through a carried key or value.
            hist = torch.zeros((1, mem.stem.history, mem.stem.channels), dtype=torch.int32, device="cuda")
            past = None
            for j in range(start, start+count, args.length):
                length = min(args.length, start+count-j)
                chunk = F.pad(seq[j:j+length+1], (0, -length%story.model.window), value=3)[None]
                bits, y, base_loss, u, logits, _, ids = frozen(story, chunk, conditional=True)
                features, new = mem.stem.forward(bits, hist)
                ref, refhist = control.stem.forward(bits, hist)
                errors += torch.count_nonzero(features != ref)+torch.count_nonzero(refhist != new)
                hist = new
                d = {}
                loss, gate, past = mem.teacher(features, y, base_loss, u, past, logits=logits, ids=ids,
                                               diagnostics=d)
                worst = torch.maximum(worst, d["error"][:, :length].amax())
                for k, value in enumerate((base_loss, loss, gate, loss < base_loss, d["base"] == y,
                                            d["prediction"] == y, d["base"] != d["prediction"])):
                    stats[k] += value[:, :length].double().sum()
                stats[-1] += length
                del logits
        video.check()
        story.check()
        if errors.item():
            raise ArithmeticError("Memory projection replay changed features")
        if not worst.item() < 5.e-5 or int(stats[-1]) != targets-omitted:
            raise ArithmeticError("Inconsistent memory scores or target counts")
        log(split=args.split, book=r["id"], excluded=omitted, spans=len(parts), **summary(stats))
        total += stats
    log(summary=True, split=args.split, books=len(rows), memory=digest(args.memory),
        window=story.model.window, capacity=mem.capacity, video=video.stats(),
        base_stats=story.stats(), errors=0, strict=args.strict, excluded=excluded,
        max_nll_error=worst.item(), **summary(total))


def summary(stats):
    base, nll, gate, improved, old, hits, changed, n = stats.tolist()
    return dict(targets=int(n), base=base/n, nll=nll/n, delta=(nll-base)/n, perplexity=math.exp(nll/n),
                base_perplexity=math.exp(base/n), mean_gate=gate/n, improved=int(improved),
                top1=hits/n, base_top1=old/n, changed_top1=int(changed), correct=int(hits), base_correct=int(old))


def main(args):
    args.neighborhood = args.neighborhood or args.disjoint
    args.conditional = args.conditional or args.neighborhood
    if args.action == "train" and (args.steps < 1 or args.interval < 1 or not args.out or
                                    args.batch < 1 or not 0 < args.lr <= 8):
        raise ValueError("Invalid training schedule")
    if args.action == "score" and not args.memory:
        raise ValueError("Specify trained memory weights")
    if args.action != "score" and (args.strict or args.quant):
        raise ValueError("Strict exclusions and quantization controls are for scoring")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    if args.budget:
        mem = torch.cuda.get_device_properties(0).total_memory
        if torch.cuda.mem_get_info()[0] < (args.budget+2048)*2**20:
            raise RuntimeError("Insufficient headroom for memory training")
        torch.cuda.set_per_process_memory_fraction(args.budget*2**20/mem)
    base = local(args.model)
    with ExitStack() as stack:
        mode = "quant" if args.quant else "cuda" if args.cuda else "hybrid"
        s = Story(stack, base, local("prose.model"), mode, verify=True, bits=args.bits)
        if not 0 < args.length <= 32768 or args.length%s.model.window:
            raise ValueError("Use a positive whole number of transformer windows")
        video = TensorOps() if mode != "hybrid" else Pair(stack, True, inference=(args.action == "score"))
        sha = digest(base)
        log(action=args.action, model=args.model, step=s.step, sha256=sha, data=str(args.data),
            scalars_only=args.scalars_only, backend=mode, activation_bits=args.bits if args.quant else None)
        if args.action == "train":
            train(args, s, video, sha)
        else:
            score(args, s, video, base)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "score"))
    p.add_argument("--model", default="novel.npz")
    p.add_argument("--data", type=Path, default=Path("work/prose"))
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--capacity", type=int, default=1024)
    p.add_argument("--seed", type=int, default=11378)
    p.add_argument("--lr", type=float, default=1.2)
    p.add_argument("--scalars-only", action="store_true")
    p.add_argument("--conditional", action="store_true", help="Train a word-conditional memory")
    p.add_argument("--neighborhood", action="store_true", help="Add nearby word matches to conditional retrieval")
    p.add_argument("--disjoint", action="store_true", help="Exclude query words from the matched surroundings")
    p.add_argument("--queries", type=int, default=0, help="Training queries per sequence, zero selects all")
    p.add_argument("--interval", type=int, default=80)
    p.add_argument("--out", type=Path)
    p.add_argument("--memory", type=Path)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--strict", action="store_true", help="Exclude contexts touching exact 32-token overlaps")
    p.add_argument("--quant", action="store_true", help="Score the all-projection integer path on CUDA")
    p.add_argument("--bits", type=int, choices=range(4,9), default=8)
    p.add_argument("--budget", type=int)
    p.add_argument("--cuda", action="store_true", help="Emulate the codec path on CUDA for rapid experiments")
    main(p.parse_args())
