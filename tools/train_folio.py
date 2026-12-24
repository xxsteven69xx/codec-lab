"""Train the larger transformer on Tower with synchronous video gradients.

All microbatches within a step see identical weights. The GPU's compute stream
can run attention and its backward pass while the video engines prepare the
next microbatch or consume derivatives from the preceding one. Apply both
optimizers only after their respective gradients have been accumulated.
"""
import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import sentencepiece as sp
import torch
import torch.nn.functional as F

from board_guard import Isolated
from folio import Shape, Folio, export
from folio_video import FolioStem, Pair, TensorOps
from growth import start as expand
from novel import dataset, log, sample


class Corpus:
    """Read a shuffled superblock once per shard, then sample in device memory.

    Visit each full training window once per epoch, with new offsets and a
    different permutation on the next pass. Shard order depends only on epoch.
    The global step suffices to reconstruct the stream when resuming.
    """
    def __init__(self, root, window, batch, seed):
        self.root, self.window, self.batch, self.seed = root, window, batch, seed
        self.names = [p.stem for p in sorted(root.glob("train-*.bin"))] or ["train"]
        self.counts = [(root/(s+".bin")).stat().st_size//2 for s in self.names]
        self.stride = self.window*self.batch
        self.steps = [(n-1-window)//self.stride for n in self.counts]
        if min(self.steps) <= 0:
            raise ValueError("Training shard is too short")
        self.epoch = sum(self.steps)
        self.first = self.last = -1
        self.tokens = self.perm = self.index = None
        self.offsets = torch.arange(window+1, device="cuda")

    def load(self, position):
        epoch, j = divmod(position, self.epoch)
        order = list(range(len(self.names)))
        random.Random(self.seed+epoch).shuffle(order)
        for index in order:
            if j < self.steps[index]:
                break
            j -= self.steps[index]
        self.first = position-j
        self.last = self.first+self.steps[index]
        seed = 7381*(epoch+1)+index+self.seed
        offset = random.Random(seed).randrange(0, self.window)
        self.tokens = None
        self.tokens = dataset(self.root, self.names[index])[offset:]
        n = self.steps[index]*self.batch
        rng = torch.Generator(device="cuda").manual_seed(seed)
        self.perm = torch.randperm(n, device="cuda", generator=rng).view(-1, self.batch)*self.window
        self.index = index
        log(stage="shard", epoch=epoch+1, file=self.names[index], first=self.first+1,
            last=self.last, offset=offset, windows=n, seed=seed)

    def batch_at(self, position):
        if not self.first <= position < self.last:
            self.load(position)
        start = self.perm[position-self.first]
        return self.tokens[start[:, None]+self.offsets].long()


def validation_panel(data, window, per_book):
    rows = [r for r in json.loads((data/"index.json").read_text()) if r["split"] == "val"]
    raw = dataset(data, "val")
    windows = []
    for r in sorted(rows, key=lambda x:x["offset"]):
        n = (r["tokens"]-2)//window
        if n < per_book:
            raise ValueError("Validation panel exceeds the shortest book")
        idx = torch.linspace(0, n-1, per_book, device="cuda").round().long()*window+r["offset"]
        windows.append(raw[idx[:, None]+torch.arange(window+1, device="cuda")].long())
    return torch.cat(windows)


@torch.no_grad()
def validation(model, stem, panel, micro, interventions=False):
    model.eval()
    video = stem.video
    video.verify = True
    ref = stem.reference()
    stats = []
    for batch in panel.split(micro):
        x, y = batch[:, :-1], batch[:, 1:].flatten()
        bits = model.codes(x)
        a = stem.forward(bits)
        if not torch.equal(a, ref.forward(bits)):
            raise ArithmeticError("Temporal features differ from CUDA")
        controls = {"nll": a, "no_stem": torch.zeros_like(a)}
        if interventions:
            controls.update(ref.ablations(bits, by_bank=True))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = []
            for u in controls.values():
                logits = model(x, u).flatten(0, 1)
                result.append(F.cross_entropy(logits, y, reduction="sum"))
                del logits
            stats.append(torch.stack(result))
    video.check()
    vals = torch.stack(stats).sum(0)/(len(panel)*model.window)
    return dict(zip(controls, vals.tolist(), strict=True))


def body_loss(model, batch, features, chunks):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(batch[:, :-1], features)
        loss = F.cross_entropy(pred.flatten(0, 1), batch[:, 1:].flatten())/chunks
    loss.backward()
    return loss.detach()


class CapturedBody:
    """Replay only the transformer forward/backward graph.

    The learned codec weights, both optimizers, rate schedule and data loader
    remain live between calls. One graph handles a single microbatch; parameter
    gradients accumulate at stable addresses until the synchronized update.
    """
    def __init__(self, model, batch, features, chunks):
        self.ids = torch.empty_like(batch)
        self.input = torch.empty_like(features, requires_grad=True)
        self.input.grad = torch.empty_like(features)
        self.graph = torch.cuda.CUDAGraph()
        self.grad_ptrs = [p.grad.data_ptr() for p in model.parameters()]
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.input.grad.zero_()
            self.loss = body_loss(model, self.ids, self.input, chunks)

    @torch.no_grad()
    def __call__(self, batch, features):
        self.ids.copy_(batch)
        self.input.copy_(features)
        self.graph.replay()
        # The video stream may still be reading this microbatch's gradient
        # while the transformer starts the next one, so it needs its own copy.
        features.grad = self.input.grad.clone()
        return self.loss.clone()


class Synchronous:
    def __init__(self, model, stem, opt, args):
        self.model, self.stem, self.opt = model, stem, opt
        self.params = list(model.parameters())
        self.compute = torch.cuda.Stream() if args.pipeline else torch.cuda.default_stream()
        self.micro = args.micro
        self.chunks = args.batch//args.micro
        self.capture = getattr(args, "graph", False)
        if self.capture and not args.pipeline:
            raise ValueError("CUDA graph capture needs a private compute stream")
        self.body = None
        self.steps = 0

    def __call__(self, data, rate):
        use_graph = self.capture and self.steps >= 3
        self.opt.zero_grad(set_to_none=not use_graph)
        if self.body is not None and self.body.grad_ptrs != [p.grad.data_ptr() for p in self.params]:
            raise RuntimeError("A captured parameter gradient moved")
        source = torch.cuda.current_stream()
        pending, losses = [], []
        previous = None
        total_grad = 0
        def consume(job):
            features, bits, mask, event = job
            source.wait_event(event)
            features.grad.record_stream(source)
            return self.stem.gradient(bits, features.grad, mask)
        for batch in data.split(self.micro):
            bits = self.model.codes(batch[:, :-1])
            features, mask = self.stem.forward(bits, save=True)
            features.requires_grad_()
            ready = torch.cuda.Event()
            self.compute.wait_stream(source)
            with torch.cuda.stream(self.compute):
                if use_graph:
                    if self.body is None:
                        self.body = CapturedBody(self.model, batch, features, self.chunks)
                    losses.append(self.body(batch, features))
                else:
                    losses.append(body_loss(self.model, batch, features, self.chunks))
                ready.record()
            if previous is not None:
                total_grad = total_grad+consume(previous)
            previous = (features, bits, mask, ready)
            pending.append(previous)  # Keep both sides of each hand-off live.
        with torch.cuda.stream(self.compute):
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1., foreach=True)
            self.opt.step()
            total_loss = torch.stack(losses).sum()
            norm.record_stream(source)
            total_loss.record_stream(source)
        total_grad = total_grad+consume(previous)
        self.stem.update(total_grad, rate)
        source.wait_stream(self.compute)
        self.steps += 1
        return total_loss, norm


def schedule(step, total, warm, peak):
    # Short linear warmup, plateau, then cosine decay. The tail is nonzero
    # so the last saved training state can be extended in a separate run.
    u = min(1., max(0., (step/total-peak)/(1.-peak)))
    return min(1., step/warm)*(.08+.92*(1+math.cos(math.pi*u))*.5)


def optimizer(model, lr):
    params = list(model.parameters())
    return torch.optim.AdamW([dict(params=[p for p in params if p.ndim == 2]),
                              dict(params=[p for p in params if p.ndim == 1], weight_decay=0.)],
                             lr=lr, betas=(.9, .95), weight_decay=.1, fused=True)


def train(args):
    if args.micro < 1 or args.batch%args.micro or args.batch < 1 or args.steps < 1 or \
            args.interval < 1 or args.save_every < 1 or args.save_every%args.interval or args.warmup < 1 or \
            args.valid_per_book < 1 or args.sample_every < 0 or \
            not 0 <= args.plateau < 1 or min(args.lr, args.stem_lr) <= 0:
        raise ValueError("Invalid batch, schedule or checkpoint settings")
    if args.grow_from and (args.resume or args.grow_from in (args.state, args.out)):
        raise ValueError("Use a new target for expansion and a single source of weights")
    if args.cuda and args.verify_expansion:
        raise ValueError("NVENC expansion replay requires the video backend")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    shape = Shape(args.width, args.depth, args.inner, args.window, args.channels, args.dropout, args.banks)
    tokenizer = args.data/"prose.model"
    vocab = sp.SentencePieceProcessor(model_file=str(tokenizer))
    index = hashlib.sha256((args.data/"index.json").read_bytes()).hexdigest()
    dimensions = asdict(shape)
    if shape.banks == 1:
        dimensions.pop("banks")  # Checkpoints made before multi-bank support.
    recipe = dict(shape=dimensions, seed=args.seed, batch=args.batch, micro=args.micro, steps=args.steps,
                  warmup=args.warmup, lr=args.lr, stem_lr=args.stem_lr, plateau=args.plateau,
                  tokenizer=hashlib.sha256(tokenizer.read_bytes()).hexdigest(), corpus=index,
                  valid_per_book=args.valid_per_book, pipeline=args.pipeline, dual=args.dual)
    if args.cuda:
        recipe["backend"] = "cuda"
    if args.graph:
        recipe["graph"] = True
    with ExitStack() as stack:
        board = stack.enter_context(Isolated(args.cap, exclusive=args.isolated))
        corpus = Corpus(args.data, shape.window, args.batch, args.seed)
        panel = validation_panel(args.data, shape.window, args.valid_per_book)
        model = Folio(shape).cuda()
        params = list(model.parameters())
        opt = optimizer(model, args.lr)
        video = TensorOps() if args.cuda else Pair(stack, True, dual=args.dual)
        stem = FolioStem(video, shape.channels, banks=shape.banks)
        engine = Synchronous(model, stem, opt, args)
        previous, best = 0, 100.
        if args.resume:
            state = torch.load(args.resume, map_location="cpu", weights_only=True)
            if "growth" in state["recipe"]:
                recipe["growth"] = state["recipe"]["growth"]
            if state["recipe"] != recipe:
                raise ValueError("Changed recipe: cannot resume this schedule")
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            stem.opt.master, stem.opt.velocity = state["master"].cuda(), state["velocity"].cuda()
            stem.opt.refresh()
            stem.w = stem.opt.w
            torch.cuda.set_rng_state(state["rng"])
            previous, best = state["step"], state["best"]
            del state
        elif args.grow_from:
            recipe["growth"] = expand(args.grow_from, recipe, model, stem, opt, panel,
                                      projections=args.verify_expansion)
            previous = recipe["growth"]["parent_step"]
            baseline = validation(model, stem, panel, args.micro, interventions=True)
            log(stage="baseline", step=previous, valid=baseline, tokens=previous*corpus.stride)
        origin = recipe.get("growth", {}).get("parent_step", 0)
        stop = args.stop_step or args.steps
        if not origin <= previous < stop <= args.steps:
            raise ValueError("Stop must follow the checkpoint and fall in the schedule")
        log(stage="init", model="folio", device=torch.cuda.get_device_name(), torch=torch.__version__,
            parameters=sum(p.numel() for p in params)+stem.w.numel(), video_parameters=stem.w.numel(),
            train_tokens=sum(corpus.counts), tokens_per_step=corpus.stride, steps_per_epoch=corpus.epoch,
            validation_tokens=len(panel)*shape.window, resumed=previous, **recipe)
        losses, norms = [], []
        stem_start = stem.w.clone()
        start = prev = time.perf_counter()
        energy = board.energy() if board else None
        for step in range(previous+1, stop+1):
            model.train()
            video.verify = step <= previous+3 or step%args.interval == 0 or step == stop
            rate = schedule(step-origin, args.steps-origin, args.warmup, args.plateau)
            opt.param_groups[0]["lr"] = opt.param_groups[1]["lr"] = args.lr*rate
            batch = corpus.batch_at(step-1)
            loss, norm = engine(batch, rate*args.stem_lr)
            losses.append(loss)
            norms.append(norm)
            if video.verify:
                video.check()
            if board and (step%16 == 0 or board.problem):
                board.check()
            if step not in (previous+1, previous+32, stop) and step%args.interval:
                continue
            train_loss = torch.stack(losses).mean().item()
            grad_max = torch.stack(norms).max().item()
            elapsed = time.perf_counter()-prev
            end_energy = board.energy() if board else None
            stats = validation(model, stem, panel, args.micro,
                               interventions=(step == stop or step%args.save_every == 0))
            if not math.isfinite(sum(stats.values())+train_loss+grad_max):
                raise ArithmeticError("Nonfinite loss or gradient")
            if stats["nll"] < best:
                best = stats["nll"]
                if args.out:
                    export(args.out, model, stem, step, tokenizer, step*corpus.stride, best)
            log(stage="progress", step=step, tokens=step*corpus.stride, lr=args.lr*rate,
                stage_tokens=(step-origin)*corpus.stride,
                train_loss=train_loss, max_grad_norm=grad_max, valid=stats, best=best,
                tokens_sec=len(losses)*corpus.stride/elapsed,
                train_s=elapsed, elapsed_s=time.perf_counter()-start,
                train_board_J=(end_energy-energy)/1000 if energy and end_energy else None,
                changed_integer_weights=int((stem.w != stem_start).sum()),
                changed_by_bank=(stem.w != stem_start).reshape(shape.banks, -1).sum(1).tolist(),
                peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                board=board.check() if board else None, errors=int(video.errors.item()), **video.stats())
            if args.sample_every and (step == stop or step%args.sample_every == 0):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prompt = "When the door opened, I saw"
                    log(stage="sample", step=step, prompt=prompt,
                        continuation=sample(model, stem, vocab, prompt, 88, .75, repetition=.13))
            video.check()
            if args.state and (step == stop or step%args.save_every == 0):
                temp = args.state.with_suffix(".part")
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), master=stem.opt.master,
                                velocity=stem.opt.velocity, rng=torch.cuda.get_rng_state(), recipe=recipe,
                                step=step, best=best), temp)
                temp.replace(args.state)
            losses.clear()
            norms.clear()
            prev = time.perf_counter()
            energy = board.energy() if board else None
        log(stage="done", step=stop, best=best, errors=int(video.errors.item()),
            isolation=board.summary() if board else None, counters=video.stats())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("work/shelf"))
    p.add_argument("--out", type=Path)
    p.add_argument("--state", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--grow-from", type=Path, help="Start a fresh schedule at an existing training state")
    p.add_argument("--verify-expansion", action="store_true", help="Also check predictions on all NVENC projections")
    p.add_argument("--cuda", action="store_true", help="Use CUDA for the exact integer feature path during training")
    p.add_argument("--graph", action="store_true", help="Capture one transformer microbatch after three warmup steps")
    p.add_argument("--seed", type=int, default=67049)
    p.add_argument("--steps", type=int, default=220000)
    p.add_argument("--stop-step", type=int)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--inner", type=int, default=2048)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--banks", type=int, default=1)
    p.add_argument("--dropout", type=float, default=.015)
    p.add_argument("--lr", type=float, default=.00055)
    p.add_argument("--stem-lr", type=float, default=.38)
    p.add_argument("--plateau", type=float, default=.28)
    p.add_argument("--warmup", type=int, default=1400)
    p.add_argument("--interval", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=4000)
    p.add_argument("--sample-every", type=int, default=8000)
    p.add_argument("--valid-per-book", type=int, default=32)
    p.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dual", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--isolated", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cap", type=int, default=10240)
    train(p.parse_args())
