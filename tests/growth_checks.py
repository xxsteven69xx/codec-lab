"""Independent GPU checks for the extended causal banks and progressive depth growth."""
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from folio import Folio, Shape, export, restore
from folio_checks import Control, match
from folio_video import FolioStem, Pair, temporal
from growth import adam_ids, parameter, itinerary, start
from novel import log
from train_folio import optimizer, Synchronous
from video_linear import Linear
from video_train import VideoSGD


def direct(z, banks, reverse=False):
    v = 2*z
    for k, (dst, src) in enumerate(zip(v.chunk(2*banks, -1), z.chunk(2*banks, -1), strict=True)):
        for lag in (2**k, 2**(k+1)):
            if reverse:
                dst[:, :-lag] += src[:, lag:]
            else:
                dst[:, lag:] += src[:, :-lag]
    return (v+2)//4


@torch.no_grad()
def bank_test(banks):
    torch.manual_seed(5161)
    with ExitStack() as stack:
        video = Pair(stack, True)
        stem = FolioStem(video, banks=banks)
        compared = 0
        for n in (1, 3, 4, 15, 16, 31, 40, 63, 64, 65, 123, 256, 513):
            bits = torch.randint(2, (3, n, banks*256), dtype=torch.uint8, device="cuda")
            y, mask = stem.forward(bits, save=True)
            raw = []
            for x, w in zip(bits.split(256, -1), stem.w.split(64), strict=True):
                z = ((2*x.float()-1) @ w.float().T).int()
                signed, gated = z.chunk(2, -1)
                raw.extend([signed.clamp(-127, 127), 8*((3*gated+16)//32).clamp(0, 15)])
            z = torch.cat(raw, -1)
            compared += match(direct(z, banks), y*32)
            compared += match(direct(z, banks, True), temporal(z, True, video.mix, banks))
            hist = torch.zeros((3, 4**banks, banks*64), dtype=torch.int32, device="cuda")
            values = []
            for chunk in bits.split(37, 1):
                a, hist = stem.forward(chunk, hist)
                values.append(a)
            compared += match(torch.cat(values, 1), y)
            compared += match(hist[:, -min(n, 4**banks):], z[:, -min(n, 4**banks):])
            # Different scales per bank expose accidental global normalization.
            delta = torch.randint(-5, 6, y.shape, dtype=torch.int32, device="cuda").float()
            for i, a in enumerate(delta.chunk(banks, -1)):
                a.mul_(2.**(-5*i))
            q = torch.cat([(a*torch.rsqrt(a.square().mean()+1e-25)*22).round().clamp(-127, 127).int()
                           for a in delta.chunk(banks, -1)], -1)
            d = (direct(q, banks, True)*mask/8).round().clamp(-4, 4)
            expected = torch.cat([v.flatten(0, 1).T @ (2*u.flatten(0, 1).float()-1)
                                  for u, v in zip(bits.split(256, -1), d.split(64, -1), strict=True)])
            compared += match(expected, stem.gradient(bits, delta, mask))
            software = FolioStem(Control(), weight=stem.w, banks=banks)
            compared += match(mask, software.forward(bits, save=True)[1])
        ref = VideoSGD(Control(), stem.w.float(), groups=banks)
        ref.master = stem.opt.master.clone()
        for _ in range(5):
            grad = torch.randint(-40, 41, stem.w.shape, dtype=torch.int32, device="cuda")
            grad[:64] *= 100
            if banks == 3:
                grad[128:].zero_()
            rng = torch.cuda.get_rng_state()
            stem.update(grad, .67)
            torch.cuda.set_rng_state(rng)
            ref.step(grad, .67)
            compared += match(stem.w, ref.w)
            compared += match(stem.opt.master, ref.master)+match(stem.opt.velocity, ref.velocity)
        if banks == 3 and torch.any(stem.opt.velocity[128:]):
            raise ArithmeticError("Cross-bank momentum leakage")
        video.check()
        log(test="causal_banks", banks=banks, history=stem.history, compared=compared,
            errors=0, **video.stats())


def check_optimizer(parent, previous, model, opt):
    inherited, fresh = 0, 0
    pids = adam_ids(parent, previous)
    plan = itinerary(parent.shape.depth, model.shape.depth)
    for name, p in model.named_parameters():
        src, keep = parameter(name, plan, parent.shape.banks)
        if keep:
            old = previous["state"][pids[src]]
            for k in ("step", "exp_avg", "exp_avg_sq"):
                inherited += match(old[k], opt.state[p][k])
        elif p in opt.state:
            raise ArithmeticError("Unexpected inherited moments in inserted block")
        else:
            fresh += p.numel()
        if src is None and torch.count_nonzero(p):
            raise ArithmeticError("A new residual output matrix is nonzero")
    return inherited, fresh


@torch.no_grad()
def hardware_logits(model, stem, x, video):
    op = Linear(video, verify=True, groups=4, tight=True, native=True)
    try:
        ref = Linear()
        cache, expected, preds = [], [], []
        hist = torch.zeros((1, stem.history, model.channels), dtype=torch.int32, device="cuda")
        for token in x.split(1, 1):
            z, hist = stem.forward(model.codes(token), hist)
            logits = model(token, z, cache, op, op)
            check = model(token, z, expected, ref, ref)
            match(logits, check)
            preds.append(logits)
        op.check()
        stats = op.stats()
        if stats["linear_projections"] != (4*model.shape.depth+model.shape.banks+1)*x.numel() or \
                stats["linear_outputs"] != stats["linear_checked"]:
            raise ArithmeticError("Missing dense projection")
        return torch.cat(preds, 1), stats
    finally:
        op.close()


def fingerprint(model, stem, opt):
    digest = hashlib.sha256()
    state = [*model.parameters(), stem.opt.master, stem.opt.velocity, stem.w]
    for p in model.parameters():
        state.extend(opt.state[p][k] for k in ("step", "exp_avg", "exp_avg_sq"))
    for p in state:
        digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def grow(folder, hardware):
    torch.manual_seed(68033)
    with ExitStack() as stack:
        stack.enter_context(sdpa_kernel(SDPBackend.MATH))
        video = Pair(stack, True) if hardware else Control()
        if not hardware:
            video.check = lambda: None
        panel = torch.randint(5, 8192, (3, 257), device="cuda")
        cfg = SimpleNamespace(pipeline=hardware, batch=4, micro=2)
        checkpoints = []
        parent = previous = None
        for banks in (1, 2, 3):
            shape = Shape(width=768, depth=2*banks, inner=256, window=256, banks=banks)
            m = Folio(shape).cuda()
            s = FolioStem(video, banks=banks)
            opt = optimizer(m, .0003)
            recipe = dict(shape=asdict(shape), batch=4, seed=68033, valid_per_book=1,
                          tokenizer="test", corpus="synthetic")
            if banks == 1:
                recipe["shape"].pop("banks")
            else:
                start(folder/"parent.pt", recipe, m, s, opt, panel)
                carried, fresh = check_optimizer(parent, previous, m, opt)
                match(old_velocity, s.opt.velocity[:parent.channels])
                match(old_master, s.opt.master[:parent.channels])
                if hardware:
                    actual, counts = hardware_logits(m, s, panel[:1, :3], video)
                    match(actual, baseline)
                    log(test="video_identity", banks=banks, depth=shape.depth,
                        moments=carried, new_parameters=fresh, logits=actual.numel(), errors=0, **counts)
                    del actual
                del parent, previous
            train = Synchronous(m, s, opt, cfg)
            before = s.w.clone()
            m.train()
            for _ in range(4):
                data = torch.randint(5, 8192, (cfg.batch, 257), device="cuda")
                loss, norm = train(data, 1.5)
                if not torch.isfinite(loss+norm):
                    raise ArithmeticError("Nonfinite loss or norm")
                video.check()
            changed = (s.w != before).view(banks, -1).sum(1).tolist()
            if min(changed) <= 0 or any(not torch.count_nonzero(b.weight) for b in m.bridges):
                raise ArithmeticError("An inserted bank failed to learn")
            if any(not torch.count_nonzero(p) for layer in m.blocks for p in
                   (layer.out.weight, layer.down.weight)):
                raise ArithmeticError("An inserted layer failed to learn")
            m.eval()
            checkpoints.append(fingerprint(m, s, opt))
            log(test="growth_replay", hardware=hardware, depth=shape.depth, banks=banks, loss=loss.item(),
                changed_by_bank=changed, sha256=checkpoints[-1], errors=0)
            if banks < 3:
                if hardware:
                    baseline, _ = hardware_logits(m, s, panel[:1, :3], video)
                parent, previous = m, opt.state_dict()
                old_master, old_velocity = s.opt.master, s.opt.velocity
                torch.save(dict(model=m.state_dict(), opt=previous, master=old_master, velocity=old_velocity,
                                rng=torch.cuda.get_rng_state(), recipe=recipe, step=banks*4,
                                best=loss.item()), folder/"parent.pt")
            else:
                path = folder/"roundtrip.npz"
                vocab = Path("prose.model")
                export(path, m, s, 12, vocab, 12288, loss.item())
                loaded, branch = restore(path, vocab, video)
                match(s.w, branch.w)
                for a, b in zip(m.parameters(), loaded.parameters(), strict=True):
                    match(a.half().float(), b)
            del train, opt, m, s
        video.check()
        return checkpoints


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    for n in (2, 3):
        bank_test(n)
    with tempfile.TemporaryDirectory(dir="work") as tmp:
        gold = grow(Path(tmp), False)
        real = grow(Path(tmp), True)
        if gold != real:
            raise ArithmeticError("Video and CUDA expanded states disagree")
        log(test="growth_complete", identical_states=len(real), steps=12, errors=0,
            peak_MiB=torch.cuda.max_memory_allocated()/2**20)
