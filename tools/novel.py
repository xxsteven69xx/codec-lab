"""A subword transformer with a jointly trained H.264/AV1 temporal branch."""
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
from torch import nn
import torch.nn.functional as F

from video_train import TemporalStem, Video

VOCAB, WIDTH, WINDOW = 8192, 512, 256
DEPTH, HEADS, CHANNELS = 12, 8, 16
DIM_FF = WIDTH*3


def log(**data):
    print(json.dumps(data), flush=True)


def linear(x, weight):
    return F.linear(x, weight)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(WIDTH, bias=False)
        self.ln2 = nn.LayerNorm(WIDTH, bias=False)
        self.qkv = nn.Linear(WIDTH, 3*WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.up = nn.Linear(WIDTH, DIM_FF, bias=False)
        self.down = nn.Linear(DIM_FF, WIDTH, bias=False)

    def forward(self, x, cache, i, pos, proj):
        b, t, d = x.shape
        qkv = proj(self.ln1(x), self.qkv.weight)
        q, k, v = qkv.view(b, t, 3, HEADS, d//HEADS).permute(2, 0, 3, 1, 4).unbind()
        if cache is not None:
            if pos:
                prev_k, prev_v = cache[i]
                k, v = torch.cat((prev_k, k), 2), torch.cat((prev_v, v), 2)
                cache[i] = k, v
            else:
                cache.append((k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(pos == 0))
        x = x+proj(y.transpose(1, 2).contiguous().view(b, t, d), self.out.weight)
        a = F.gelu(proj(self.ln2(x), self.up.weight), approximate="tanh")
        return x+proj(a, self.down.weight)


class Novel(nn.Module):
    window, channels = WINDOW, CHANNELS

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.pos = nn.Parameter(torch.empty(WINDOW, WIDTH))
        self.codec = nn.Linear(CHANNELS, WIDTH, bias=False)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH, bias=False)
        for name, p in self.named_parameters():
            if p.ndim == 1:
                continue
            std = .02
            if name.endswith(("down.weight", "out.weight")):
                std /= math.sqrt(2*DEPTH)
            if name == "pos":
                std = .006
            if name == "codec.weight":
                std = .003
            nn.init.normal_(p, std=std)

    @torch.no_grad()
    def codes(self, ids):
        # Stop gradient through discrete sign extraction. The embedding itself
        # receives dense gradients through the residual path and tied readout.
        return (F.embedding(ids, self.embed.weight[:, :256]) >= 0).byte()

    def forward(self, ids, features, cache=None, proj=linear, head=linear, *, hidden=False):
        pos = cache[0][0].shape[2] if cache else 0
        t = ids.shape[1]
        if pos+t > WINDOW or (pos and t != 1):
            raise ValueError("Context overflow or invalid cache")
        x = self.embed(ids)
        if self.training:
            # The causal video features remain available on masked tokens.
            x = x*(torch.rand((*ids.shape, 1), device=ids.device) >= .035)
        x = x+self.pos[pos:pos+t]+proj(features, self.codec.weight)
        for i, layer in enumerate(self.blocks):
            x = layer(x, cache, i, pos, proj)
        if hidden:
            return self.norm(x)
        if cache is not None:
            x = x[:, -1:]
        return head(self.norm(x), self.embed.weight)


def software_stem(bits, w):
    z = ((bits.float()*2-1) @ w.float().T).clamp(-127, 127)
    pad = F.pad(z, (0, 0, 2, 0))
    return torch.floor((pad[:, :-2]+pad[:, 1:-1]+2*z+2)/4)/32


def continuation(tokenizer, ids):
    # SentencePiece strips a leading space when it decodes an isolated suffix.
    # The generated IDs never include reserved tokens, so only whitespace
    # markers and our paragraph symbol need conversion.
    return "".join(tokenizer.id_to_piece(i) for i in ids).replace("▁", " ").replace("<p>", "\n")


def avoid_phrases(logits, prefix, strength):
    """Downweight words that would repeat a recent trigram or four-gram.

    A maximum over occurrences prevents a frequent name or punctuation
    mark from accumulating an arbitrarily large penalty. No word is banned.
    """
    if not strength or prefix.size(1) < 3:
        return logits
    ids = prefix[:, -256:]
    windows = F.pad(ids, (1, 0), value=-1).unfold(1, 4, 1)
    same2 = (windows[:, :, 1:3] == ids[:, None, -2:]).all(-1)
    same3 = same2 & (windows[:, :, 0] == ids[:, -3:-2])
    amount = (.5*same2+1.5*same3)*strength
    penalty = torch.zeros_like(logits)
    penalty.scatter_reduce_(1, windows[:, :, 3], amount.to(logits.dtype), "amax")
    return logits-penalty


@torch.no_grad()
def sample(model, stem, tokenizer, prompt, length=72, temp=.77, seed=118, proj=linear, head=linear,
           *, return_ids=False, repetition=0., first_token=None, emit=None, chunk_size=8, memory=None,
           details=None, phrase=0., sinks=None):
    if not 0. <= temp <= 1.5 or not 1 <= length <= 768 or not 0. <= repetition <= 2. or not 0. <= phrase <= 3.:
        raise ValueError("Invalid generation settings")
    device = model.embed.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    window = model.window
    limit = window+memory.capacity if memory is not None else window
    source_ids = tokenizer.encode(prompt.replace("\n", "<p>")) or [1]
    ids = source_ids[-limit:]
    gates = []
    if details is not None:
        details.update(prompt_tokens=len(source_ids), used_prompt_tokens=len(ids))
    x = torch.tensor([ids], device=device, dtype=torch.long)
    state = x.new_empty((1, len(ids)+length))
    state[:, :len(ids)].copy_(x)
    emitted = 0
    if sinks is not None and not hasattr(model, "rolling"):
        raise ValueError("This model has no rotary cache")
    cache = [] if sinks is None else model.rolling(sinks)
    recall = memory.session() if memory is not None else None
    history = torch.zeros((1, getattr(stem, "history", 2), model.channels), dtype=torch.int32, device=device)
    if sinks is not None and len(ids) > window:
        parts = x.split(window, 1)
        for part in parts[:-1]:
            earlier, history = stem.forward(model.codes(part), history)
            h = model(part, earlier, cache, proj, head, hidden=True)
            recall.observe(part, h)
        x = parts[-1]
    elif recall is not None and len(ids) > window:
        # Earlier windows contribute their observed labels. The transformer
        # still receives its entire most recent window before the first draw.
        for part in x[:, :-window].split(window, 1):
            earlier = stem.forward(model.codes(part))
            h = model(part, earlier, proj=proj, head=head, hidden=True)
            recall.observe(part, h)
        x = x[:, -window:]
    for step in range(length):
        pos = len(ids)+step
        replayed = False
        if sinks is None and cache and cache[0][0].size(2) == window:
            cache.clear()
            x = state[:, pos-window//2:pos]
            history.zero_()
            replayed = True
        feat, history = stem.forward(model.codes(x), history)
        if recall is None:
            logits = model(x, feat, cache, proj, head)[:, -1].float()
        else:
            hidden = model(x, feat, cache, proj, head, hidden=True)
            logits = head(hidden[:, -1:], model.embed.weight)[:, -1].float()
            logits = recall.combine(x, hidden, logits, replayed=replayed)
            if details is not None:
                gates.append(recall.last_gate)
        logits[:, :4] = -torch.inf
        if repetition:
            recent = state[:, max(0, pos-64):pos]
            logits.scatter_add_(1, recent, torch.full_like(recent, -repetition, dtype=logits.dtype))
        if temp == 0:
            x = logits.argmax(1, keepdim=True)
        else:
            if phrase:
                logits = avoid_phrases(logits, state[:, :pos], phrase)
            v, j = logits.topk(40)
            v = v/temp
            p = v.softmax(1)
            v.masked_fill_(p.cumsum(1)-p > .95, -torch.inf)
            noise = torch.empty_like(v).exponential_(generator=rng).log_()
            x = j.gather(1, (v-noise).argmax(1, keepdim=True))
        state[:, pos:pos+1].copy_(x)
        if not step and first_token is not None:
            first_token(len(ids))
        if emit is not None and (not step or step+1 == length or step+1-emitted >= chunk_size):
            # Only the user-visible completion leaves the GPU. Hidden states,
            # weight digits, history and motion records stay resident.
            fragment = state[0, len(ids)+emitted:pos+1].tolist()
            emitted = step+1
            emit(emitted, continuation(tokenizer, fragment))
    out = state[0, len(ids):].tolist()
    if gates:
        details.update(mean_gate=torch.stack(gates).mean().item(), memory_entries=recall.labels.size(1))
    if details is not None and sinks is not None:
        details.update(sinks=sinks, processed_tokens=cache.seen, cached_tokens=cache.size)
    if return_ids:
        return out
    return continuation(tokenizer, out)


def export(name, model, stem, step, tokenizer):
    data = {k: p.detach().half().cpu().numpy() for k, p in model.state_dict().items()}
    data.update(stem=stem.w.cpu().numpy(), step=step,
                tokenizer=hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    temp = name.with_suffix(".tmp.npz")
    np.savez(temp, **data)
    temp.replace(name)


def restore(path, tokenizer, video, *, device="cuda"):
    model = Novel()
    with np.load(path, allow_pickle=False) as f:
        if str(f["tokenizer"]) != hashlib.sha256(tokenizer.read_bytes()).hexdigest():
            raise ValueError("Checkpoint and vocabulary do not match")
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in model.state_dict()}, strict=True)
        weights = torch.tensor(f["stem"], device=device)
    return model.to(device).eval(), TemporalStem(video, weight=weights)


def dataset(directory, split):
    a = np.fromfile(directory/(split+".bin"), dtype="<i2")
    if int(a.min()) < 0 or int(a.max()) >= VOCAB:
        raise ValueError("Corrupt token stream")
    return torch.tensor(a, device="cuda")


@torch.no_grad()
def validation(model, stem, valid, n=64):
    model.eval()
    losses, ablated = [], []
    for i in range(0, n, 16):
        batch = valid[i*WINDOW:(i+16)*WINDOW+1].long().unfold(0, WINDOW+1, WINDOW)
        x, y = batch[:, :-1], batch[:, 1:].flatten()
        bits = model.codes(x)
        features = stem.forward(bits)
        if not torch.equal(features, software_stem(bits, stem.w)):
            raise ArithmeticError("Temporal stem does not match CUDA")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for z, result in [(features, losses), (torch.zeros_like(features), ablated)]:
                result.append(F.cross_entropy(model(x, z).flatten(0, 1), y))
    stem.video.check()
    return torch.stack(losses).mean().item(), torch.stack(ablated).mean().item()


def train(args):
    torch.manual_seed(14801)
    torch.set_float32_matmul_precision("highest")
    tokenizer_path = args.data/"prose.model"
    tok = sp.SentencePieceProcessor(model_file=str(tokenizer_path))
    train_ids = dataset(args.data, "train")
    valid = dataset(args.data, "val")
    model = Novel().cuda()
    params = list(model.parameters())
    opt = torch.optim.AdamW([dict(params=[p for p in params if p.ndim == 2]),
                             dict(params=[p for p in params if p.ndim == 1], weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95), weight_decay=.1, fused=True)
    sequence = torch.arange(WINDOW+1, device="cuda")
    with ExitStack() as stack:
        video = Video(stack, verify=True)
        stem = TemporalStem(video, CHANNELS)
        previous = 0
        best = 100.
        if args.resume:
            state = torch.load(args.resume, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            stem.opt.master, stem.opt.velocity = state["master"].cuda(), state["velocity"].cuda()
            stem.opt.refresh()
            stem.w = stem.opt.w
            torch.cuda.set_rng_state(state["rng"])
            previous, best = state["step"], state["best"]
            del state
        log(device=torch.cuda.get_device_name(), seed=14801, train_tokens=len(train_ids), window=WINDOW,
            parameters=sum(p.numel() for p in params)+stem.w.numel(), video_parameters=stem.w.numel(),
            steps=args.steps, batch=args.batch, lr=args.lr, resumed=previous, channels=CHANNELS,
            vocabulary=VOCAB, depth=DEPTH, width=WIDTH, torch=torch.__version__)
        start = time.perf_counter()
        prev = start
        losses = []
        stop = args.stop_step or args.steps
        if not previous < stop <= args.steps:
            raise ValueError("The stopping step must follow the checkpoint and be within the schedule")
        for step in range(previous+1, stop+1):
            model.train()
            video.verify = step <= previous+3 or step%args.interval == 0
            phase = step/args.steps
            rate = min(1., step/args.warmup)*(.1+.9*(1+math.cos(math.pi*phase))/2)
            opt.param_groups[0]["lr"] = opt.param_groups[1]["lr"] = args.lr*rate
            start_ids = torch.randint(0, len(train_ids)-WINDOW, (args.batch, 1), device="cuda")
            data = train_ids[start_ids+sequence].long()
            x, y = data[:, :-1], data[:, 1:]
            bits = model.codes(x)
            features = stem.forward(bits).requires_grad_()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, features)
                loss = F.cross_entropy(pred.flatten(0, 1), y.flatten())
            loss.backward()
            del pred
            # Every training step includes a video-engine gradient and update.
            stem.backward_and_step(bits, features.grad, .38*rate)
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            losses.append(loss.detach())
            if video.verify:
                video.check()
            if step in (previous+1, previous+50, stop) or step%args.interval == 0:
                video.verify = True
                v, no_stem = validation(model, stem, valid)
                elapsed = time.perf_counter()-prev
                rate_tok = len(losses)*args.batch*WINDOW/elapsed
                train_loss = torch.stack(losses).mean().item()
                if not math.isfinite(v+train_loss):
                    raise ArithmeticError("Nonfinite validation or training loss")
                if v < best:
                    best = v
                    export(args.out, model, stem, step, tokenizer_path)
                log(step=step, tokens=step*args.batch*WINDOW, train_loss=train_loss, val_loss=v,
                    no_stem_loss=no_stem, lr=args.lr*rate, tokens_sec=rate_tok,
                    elapsed_s=time.perf_counter()-start, peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                    changed_master=int((stem.opt.initial != stem.opt.master).sum().item()),
                    errors=video.errors.item(), **video.count)
                if step == stop or (step >= 500 and step%args.sample_every == 0):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        prompt = "When the door opened, I saw"
                        log(at=step, prompt=prompt, continuation=sample(model, stem, tok, prompt))
                if args.save_state and (step == stop or step%args.save_every == 0):
                    temp = args.save_state.with_suffix(".part")
                    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), master=stem.opt.master,
                                    velocity=stem.opt.velocity, rng=torch.cuda.get_rng_state(),
                                    step=step, best=best), temp)
                    temp.replace(args.save_state)
                video.check()
                losses.clear()
                prev = time.perf_counter()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("work/prose"))
    p.add_argument("--out", type=Path, default=Path("work/novel.npz"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=48000)
    p.add_argument("--stop-step", type=int, help="Stop and save without shortening the LR schedule")
    p.add_argument("--interval", type=int, default=500)
    p.add_argument("--sample-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--save-state", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--lr", type=float, default=.00065)
    p.add_argument("--warmup", type=int, default=600)
    train(p.parse_args())
