"""Small counterbalanced narrative probes; no corpus excerpts or chat templates.

These hand-written minimal pairs test a narrow behavior. For each pair both
choices occur as the correct answer equally often. A context-free preference
for either ending therefore earns exactly half credit. Report both raw forced
choice accuracy and the fraction of pairs solved in both directions.
"""
import argparse
from contextlib import ExitStack
import hashlib
import math

import torch
import torch.nn.functional as F

from codec import local
from novel import log
from prose_eval import Story


PROBES = {
    "name": [
        ("The old man's name was {}.", 'I turned to the old man. "Mr.', " Gray", " Brown"),
        ("The captain called his ship the {}.", "We sailed on board the", " Rose", " Star"),
        ("My eldest daughter was called {}.", "The name of my eldest daughter was", " Alice", " Mary"),
        ("My father had a brother named {}.", "We always called him Uncle", " John", " Henry"),
        ("The landlord of the inn was Mr. {}.", "I addressed my letter to Mr.", " Smith", " Wilson"),
        ("They had named the little boy {}.", "The little boy's name was", " Tom", " James"),
    ],
    "attribute": [
        ("Her dress was {}.", "I shall always remember her in that", " blue", " white"),
        ("I was born in {}.", "My native country is", " England", " France"),
        ("The door had been painted {}.", "The colour of the door was", " red", " green"),
        ("They offered me a hundred {}.", "I accepted their offer of a hundred", " pounds", " dollars"),
        ("We were bound for {}.", "Our destination was", " London", " Paris"),
        ("He was a {} by profession.", "All his life he had been a", " doctor", " soldier"),
    ],
    "binding": [
        ("John went to {} and Henry to {other}.", "John had gone to", " London", " Paris"),
        ("Mary had a {} dress and Alice a {other} one.", "Mary was wearing a", " red", " blue"),
        ("The first man was a {} and the second a {other}.", "The first man was a", " doctor", " lawyer"),
        ("I put the {} in my pocket and the {other} on the table.", "In my pocket I had the", " key", " letter"),
        ("The younger boy was called {} and the elder {other}.", "The younger boy's name was", " Tom", " John"),
        ("The {} was open and the {other} was shut.", "I looked through the open", " door", " window"),
    ],
    "agreement": [
        ("The {} on the other side of the street", "", " man", " men", " was", " were"),
        ("The {} of the houses", "", " roof", " roofs", " is", " are"),
        ("The {} of the two boys", "", " father", " parents", " has", " have"),
        ("The {} outside the door", "", " child", " children", " was", " were"),
        ("The {} in the road", "", " horse", " horses", " is", " are"),
        ("The {} standing by the gate", "", " woman", " women", " was", " were"),
    ],
}
FILLER = (" It was a quiet afternoon. The rain had stopped, and a little sunlight came through the "
          "clouds. From time to time a cart went slowly past the house. There was no sound except "
          "the ticking of the clock in the hall and the wind in the trees. I walked to the window "
          "and stood there for a while. At last I turned round and began to speak.")

# Both subjects are queried, and either answer is equally often correct for
# each subject. No example from these lists is supplied to a fitting routine.
ROLES = {
    "before": [
        ("Mr. Carter took the {} umbrella. Mr. Ward took the {other} umbrella.",
         "The umbrella carried by Mr. Carter was", "The umbrella carried by Mr. Ward was", " black", " brown"),
        ("Mary paid {} shillings for her gloves. Ellen paid {other} shillings for hers.",
         "For her gloves Mary paid", "For her gloves Ellen paid", " six", " ten"),
        ("The nurse left her bag in the {}. The doctor left his bag in the {other}.",
         "The nurse had left her bag in the", "The doctor had left his bag in the", " hall", " kitchen"),
        ("The captain chose the {} flag and the pilot chose the {other} flag.",
         "The flag chosen by the captain was", "The flag chosen by the pilot was", " red", " blue"),
        ("The green box held a {}. The white box held a {other}.",
         "Inside the green box I found a", "Inside the white box I found a", " watch", " ring"),
        ("The key to the stable was made of {}. The key to the cellar was made of {other}.",
         "They made the key to the stable of", "They made the key to the cellar of", " brass", " iron"),
    ],
    "after": [
        ("There was a {} by the gate and a {other} by the door.",
         "By the gate there was a", "By the door there was a", " horse", " dog"),
        ("He gave a {} to Henry. He gave a {other} to George.",
         "What he gave to Henry was a", "What he gave to George was a", " book", " letter"),
        ("She placed a {} on the right and a {other} on the left.",
         "On the right she placed a", "On the left she placed a", " table", " chair"),
        ("We saw a {} near the farm. We saw a {other} near the river.",
         "Near the farm we had seen a", "Near the river we had seen a", " fox", " deer"),
        ("The {} train went to Dover. The {other} train went to York.",
         "The train for Dover was the", "The train for York was the", " morning", " evening"),
        ("The {} coat belonged to James. The {other} coat belonged to Charles.",
         "James was the owner of the", "Charles was the owner of the", " grey", " black"),
    ],
}


def templates(group):
    if group in PROBES:
        yield from PROBES[group]
    else:
        for form, first, second, a, b in ROLES[group]:
            yield form, first, a, b
            swapped = form.replace("{}", "{first}").replace("{other}", "{}").replace("{first}", "{other}")
            yield swapped, second, a, b


def pairs(s, group, fill, *, inserted=None):
    tok = s.tok
    if fill < 0 or fill > 32768:
        raise ValueError("Invalid filler length")
    if inserted is not None and fill != len(inserted):
        raise ValueError("Passage length differs from requested length")
    pad = ""
    if fill and inserted is None:
        count = max(12, 2+fill//len(tok.encode(FILLER)))
        pad = " "+tok.decode(tok.encode(FILLER*count)[:fill]).lstrip()
    rows = []
    for form, question, a, b, *ends in templates(group):
        for one, two in ((a, b), (b, a)):
            first = form.format(one.strip(), other=two.strip())
            prompt = first+pad+(" "+question if question else "")
            # Keep the leading space of the conditional suffix. In isolation
            # the tokenizer's normalization would strip it.
            x = tok.encode(prompt)
            choices = (ends if one == a else ends[::-1]) if ends else [one, two]
            for answer in choices:
                full = tok.encode(prompt+answer)
                target = full[len(x):]
                if full[:len(x)] != x or tok.decode(full) != prompt+answer:
                    raise ValueError("Unexpected split at probe boundary")
                if inserted is not None:
                    prefix = tok.encode(first)
                    if x[:len(prefix)] != prefix:
                        raise ValueError("Unexpected split at fact boundary")
                    context = prefix+inserted+x[len(prefix):]
                else:
                    context = x
                rows.append((context, target))
    return rows


@torch.no_grad()
def grade(s, group, fill, *, inserted=None):
    return compare(s, group, fill, {"selected":s.memory}, inserted=inserted)["selected"]


@torch.no_grad()
def compare(s, group, fill, memories, *, inserted=None):
    """Share frozen transformer states across memory variants for identical prompts."""
    rows = pairs(s, group, fill, inserted=inserted)
    context = max(len(x)+len(y)-1 for x, y in rows)
    if context > 32768+128:
        raise ValueError("Probe exceeds the evaluation limit")
    begin = min(len(x)-1 for x, _ in rows)
    idx = torch.arange(begin, context, device="cuda")
    tokens = torch.tensor([(x+y[:-1])+[3]*(context-len(x)-len(y)+1) for x, y in rows], device="cuda")
    expected = torch.tensor([[-100]*(len(x)-1)+y+[-100]*(context+1-len(x)-len(y)) for x, y in rows],
                            device="cuda")
    scores = {name:[] for name in memories}
    with_memory = any(m is not None for m in memories.values())
    batch = min(8, max(1, 16384//context))
    for ids, targets in zip(tokens.split(batch), expected.split(batch), strict=True):
        # Use the same non-overlapping context windows as validation. Only
        # the optional memory carries observations over a window boundary.
        labels = torch.where(targets != -100, targets, F.pad(ids[:, 1:], (0, 1), value=3))
        tail, codes = [], []
        for j, src in enumerate(ids.split(s.model.window, 1)):
            start = j*s.model.window
            if not with_memory and start+src.size(1) <= begin:
                continue
            feat = s.stem.forward(s.model.codes(src))
            h = s.model(src, feat, proj=s.proj, hidden=True)
            if start+src.size(1) > begin:
                tail.append(h[:, max(0, begin-start):])
            if with_memory:
                codes.append((h >= 0).byte())
        logits = s.proj(torch.cat(tail, 1), s.model.embed.weight)
        base = F.cross_entropy(logits.transpose(1, 2), labels[:, begin:], reduction="none")
        if with_memory:
            from chapter import uncertainty
            bits = torch.cat(codes, 1)
            u = uncertainty(logits)
        for name, mem in memories.items():
            ce = base
            if mem is not None:
                z = mem.stem.forward(bits)
                ce, _, _ = mem.teacher(z, labels, ce, u, logits=logits, indices=idx, ids=ids)
            ce = ce.masked_fill(targets[:, begin:] == -100, 0.)
            scores[name].append(-ce.sum(1))
    out = {}
    for name, pieces in scores.items():
        z = torch.cat(pieces).reshape(-1, 2, 2)
        gain = z[:, :, 0]-z[:, :, 1]
        out[name] = dict(choices=gain.numel(), correct=int((gain>0).sum()), both=int((gain>0).all(1).sum()),
                         pairs=len(gain), mean_log_odds=gain.mean().item(), max_input=context,
                         positive_pair_effect=int((gain.mean(1)>0).sum()))
    return out


def main(args):
    torch.set_float32_matmul_precision("highest")
    path = local(args.model)
    with ExitStack() as stack:
        s = Story(stack, path, local("prose.model"), args.mode, verify=True, bits=args.bits,
                  memory=local(args.memory) if args.memory else None)
        if s.video is not None:
            s.video.fixed_rows = 32
        log(model=args.model, step=s.step, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            mode=s.mode, context=s.model.window, memory=args.memory,
            protocol="two endings, score by total conditional log probability; non-overlapping windows")
        for group in PROBES:
            for fill in ([0] if group == "agreement" else args.fill):
                result = grade(s, group, fill)
                if not math.isfinite(result["mean_log_odds"]):
                    raise ArithmeticError("Nonfinite probe score")
                log(probe=group, intervening_tokens=fill, **result)
        s.check()
        log(errors=0, **s.stats())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="novel.npz")
    p.add_argument("--memory")
    p.add_argument("--mode", choices=("hybrid", "quant", "cuda"), default="hybrid")
    p.add_argument("--bits", type=int, default=8)
    p.add_argument("--fill", type=int, nargs="+", default=[0, 96, 208])
    main(p.parse_args())
