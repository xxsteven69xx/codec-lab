"""Test the learned memory using independent streaming, batched and CUDA paths."""
import argparse
from contextlib import ExitStack
import hashlib

import torch
import torch.nn.functional as F

from chapter import Chapter, uncertainty
from codec import local
from folio_video import Pair, TensorOps
from novel import log
from prose_eval import Story


def exact(a, b):
    if not torch.equal(a, b):
        raise ArithmeticError(f"{a.shape}: {int((a != b).sum())} unequal entries")


def close(a, b, tol=3e-5):
    err = (a-b).abs().max().item()
    if not err <= tol:
        raise ArithmeticError(f"Conditional losses differ: {err}")
    return err


@torch.no_grad()
def causal(mem):
    # More tokens than the shortest configured cache. Use repeated labels
    # and a different future: the unknown next label must never be available.
    torch.manual_seed(1641)
    n = 337
    batch = torch.randint(4, 43, (2, n+1), device="cuda")
    ids, y = batch[:, :-1], batch[:, 1:]
    h = torch.randn(2, n, 256*mem.banks, device="cuda")
    logits = torch.randn(2, n, 64, device="cuda")
    base = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    u = uncertainty(logits)
    bits = mem.bits(h)
    code = mem.stem.forward(bits)
    exact(code, mem.reference().stem.forward(bits))
    loss, gate, _ = mem.teacher(code, y, base, u, logits=logits, ids=ids)
    close(loss[:, :1], base[:, :1])
    if gate[:, 0].count_nonzero():
        raise ArithmeticError("The empty cache changed the first prediction")
    cut = 138
    tail = bits.clone()
    tail[:, cut:] = 1-tail[:, cut:]
    changed = y.clone()
    changed[:, cut:] = 61
    altered = mem.stem.forward(tail)
    exact(altered[:, :cut], code[:, :cut])
    other = logits.clone()
    other[:, cut:] *= -3
    words = ids.clone()
    words[:, cut+1:] = 61
    stop, g2, _ = mem.teacher(altered, changed, base, uncertainty(other), logits=other, ids=words)
    exact(loss[:, :cut], stop[:, :cut])
    exact(gate[:, :cut], g2[:, :cut])
    # An unseen next word can change its own loss, never its own gate.
    _, g3, _ = mem.teacher(code, changed, base, u, logits=logits, ids=words)
    exact(gate[:, :cut+1], g3[:, :cut+1])
    idx = torch.arange(0, n, 7, device="cuda")
    part, _, _ = mem.teacher(code, y, base[:, idx], u[:, idx], logits=logits[:, idx], indices=idx, ids=ids)
    subsample_error = close(part, loss[:, idx])
    session = mem.session()
    out = []
    for i in range(n):
        # Mimic re-encoding when the finite transformer cache fills. Replayed
        # hidden states must not insert previously observed labels a second time.
        start = i-63 if i in (121, 247) else i
        probs = session.combine(ids[:, start:i+1], h[:, start:i+1], logits[:, i], replayed=start != i)
        label = y[:, i:i+1]
        out.append(-probs.log_softmax(1).gather(1, label))
        exact(session.labels, ids[:, max(1, i+1-mem.capacity):i+1])
    streaming_error = close(torch.cat(out, 1), loss)
    # Starting from a real multi-token prefill must yield the same first
    # distribution as stepping through the identical prefix one token at a time.
    first = mem.session()
    pre = first.combine(ids[:, :cut], h[:, :cut], logits[:, cut-1])
    prefill_error = close(-pre.log_softmax(1).gather(1, y[:, cut-1:cut]), loss[:, cut-1:cut])
    second = mem.session()
    second.observe(ids[:, :79], h[:, :79])
    check = second.combine(ids[:, 79:cut], h[:, 79:cut], logits[:, cut-1])
    close(check, pre)
    exact(second.labels, first.labels)
    hist = torch.zeros((2, mem.stem.history, mem.stem.channels), dtype=torch.int32, device="cuda")
    past, values = None, []
    for i in range(0, n, 59):
        z, hist = mem.stem.forward(bits[:, i:i+59], hist)
        ce, _, past = mem.teacher(z, y[:, i:i+59], base[:, i:i+59], u[:, i:i+59], past,
                                  logits=logits[:, i:i+59], ids=ids[:, i:i+59])
        values.append(ce)
    err = close(torch.cat(values, 1), loss)
    log(test="causality", banks=mem.banks, capacity=mem.capacity, targets=y.numel(),
        future_changed=n-cut, past_loss_mismatches=0, prefill_error=prefill_error,
        chunk_error=err, streaming_error=streaming_error, subsample_error=subsample_error,
        conditional=mem.rarity is not None, neighborhood=mem.neighborhood, disjoint=mem.disjoint, errors=0)


def replay(video, width, conditional=False, neighborhood=False, disjoint=False):
    torch.manual_seed(8643)
    prior = torch.linspace(3, 11, 128, device="cuda") if conditional else None
    mem = Chapter(video, width, 256, rarity=prior, neighborhood=neighborhood, disjoint=disjoint)
    mem.scalar.requires_grad_()
    opt = torch.optim.Adam([mem.scalar], lr=.018)
    digest = hashlib.sha256()
    for i in range(5):
        y = torch.randint(4, 100, (2, 259), device="cuda")
        h = torch.randn(2, 259, width, device="cuda")
        scores = torch.randn(2, 259, 128, device="cuda")
        bits = mem.bits(h)
        feat, mask = mem.stem.forward(bits, save=True)
        feat.requires_grad_()
        loss, g, _ = mem.teacher(feat, y, F.cross_entropy(scores.transpose(1, 2), y, reduction="none"),
                                  uncertainty(scores), logits=scores, ids=F.pad(y[:, :-1], (1,0), value=1))
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad = mem.stem.gradient(bits, feat.grad, mask)
        mem.stem.update(grad, 1.2)
        opt.step()
        for x in (loss, g, grad, mem.stem.w, mem.stem.opt.master, mem.stem.opt.velocity, mem.scalar,
                  *opt.state[mem.scalar].values()):
            digest.update(x.detach().cpu().numpy().tobytes())
    video.check()
    return digest.hexdigest()


def main(args):
    torch.set_float32_matmul_precision("highest")
    args.neighborhood = args.neighborhood or args.disjoint
    args.conditional = args.conditional or args.neighborhood
    for width in (512, 768):
        with ExitStack() as stack:
            video = Pair(stack, True)
            gold = replay(TensorOps(), width, args.conditional, args.neighborhood, args.disjoint)
            real = replay(video, width, args.conditional, args.neighborhood, args.disjoint)
            if real != gold:
                raise ArithmeticError("Video updates differ from CUDA")
            log(test="memory_training", width=width, steps=5, sha256=real, conditional=args.conditional,
                neighborhood=args.neighborhood, disjoint=args.disjoint, errors=0, **video.stats())
        with ExitStack() as stack:
            video = Pair(stack, True, inference=True)
            video.fixed_rows = 8
            prior = torch.linspace(3, 11, 64, device="cuda") if args.conditional else None
            causal(Chapter(video, width, 256, rarity=prior, neighborhood=args.neighborhood, disjoint=args.disjoint))
            video.check()
    if args.memory:
        with ExitStack() as stack:
            s = Story(stack, local(args.model), local("prose.model"), "hybrid", verify=True,
                      memory=local(args.memory))
            s.video.fixed_rows = 8
            causal(s.memory)
            for temp in (0., .75):
                r = s.generate("The first letter came from my cousin Mary.", length=48, seed=72,
                               temperature=temp, compare=True)
                log(test="memory_generation", temperature=temp, checked_tokens=r["checked_tokens"],
                    blocks=r["nvenc_dots"], hevc=r["hevc_frames"], av1=r["nvdec_frames"], errors=0)
            s.check()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="novel.npz")
    p.add_argument("--memory")
    p.add_argument("--conditional", action="store_true")
    p.add_argument("--neighborhood", action="store_true")
    p.add_argument("--disjoint", action="store_true")
    main(p.parse_args())
