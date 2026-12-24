"""Depth expansion for a pre-normalized residual transformer.

Every parent block is used once in its original order. Extra blocks start
with the preceding block's feature transforms, but both output matrices
are zero. Extra codec read-ins also start at zero. Adam moments follow the
original parameters, while each inserted parameter starts with a fresh
optimizer state. Training steps remain numbered from the original run.
"""
from dataclasses import asdict
import hashlib
import re


def readins(depth, banks):
    """Indices of the blocks that receive the causal feature banks."""
    if not 1 <= banks <= 3 or depth < banks:
        raise ValueError("Invalid number of read-ins")
    return (0, depth//2, (3*depth)//4)[:banks]


def itinerary(old, new):
    if not 1 <= old <= new:
        raise ValueError("Expansion cannot remove layers")
    originals = {i*new//old: i for i in range(old)}
    result = []
    for i in range(new):
        if i in originals:
            source = originals[i]
        result.append((source, i in originals))
    return result


def topology(parent, child):
    for field in ("width", "inner", "window", "channels"):
        if getattr(parent, field) != getattr(child, field):
            raise ValueError(f"Depth expansion cannot change {field}")
    if parent.banks > child.banks:
        raise ValueError("Cannot discard a learned video bank")
    plan = itinerary(parent.depth, child.depth)
    for a, b in zip(readins(parent.depth, parent.banks), readins(child.depth, child.banks)):
        if plan[b] != (a, True):
            raise ValueError("Expansion would move an existing video read-in")
    return plan


def parameter(name, plan, parent_banks):
    """Return source name for initialization and whether moments are retained."""
    layer = re.fullmatch(r"blocks\.(\d+)\.(.+)", name)
    if layer:
        source, original = plan[int(layer[1])]
        if not original and layer[2] in ("out.weight", "down.weight"):
            return None, False
        return f"blocks.{source}.{layer[2]}", original
    bridge = re.fullmatch(r"bridges\.(\d+)\.weight", name)
    if bridge and int(bridge[1])+1 >= parent_banks:
        return None, False
    return name, True


def adam_ids(model, state):
    ids = {}
    for ndim, group in zip((2, 1), state["param_groups"], strict=True):
        names = [k for k, v in model.named_parameters() if v.ndim == ndim]
        ids.update(zip(names, group["params"], strict=True))
    if len(ids) != len(set(ids.values())) or set(ids) != set(dict(model.named_parameters())):
        raise ValueError("Unexpected optimizer parameter order")
    return ids


def compatible(old, new):
    # A different microbatch size is fine: the scheduled data are addressed
    # in whole batches, and each step uses one snapshot for all microbatches.
    for key in ("seed", "batch", "tokenizer", "corpus"):
        if old[key] != new[key]:
            raise ValueError(f"Changed {key} would break continuity")


def migrate(parent, child, stem, opt, state):
    import torch
    plan = topology(parent.shape, child.shape)
    source = dict(parent.named_parameters())
    previous = state["opt"]
    current = opt.state_dict()
    pids = adam_ids(parent, previous)
    cids = adam_ids(child, current)
    if current["state"]:
        raise ValueError("Initialize expansion with an unused optimizer")
    retained = set()
    with torch.no_grad():
        for name, weight in child.named_parameters():
            src, original = parameter(name, plan, parent.shape.banks)
            if src is None:
                weight.zero_()
            else:
                weight.copy_(source[src])
            if original:
                moments = previous["state"][pids[src]]
                if any(moments[k].shape != weight.shape for k in ("exp_avg", "exp_avg_sq")):
                    raise ValueError(f"Invalid moments for {name}")
                current["state"][cids[name]] = moments
                retained.add(src)
        if retained != set(source) or len(current["state"]) != len(source):
            raise ValueError("Every original parameter must be retained exactly once")
        for key in ("master", "velocity"):
            value = state[key]
            if value.shape != (parent.channels, 256) or value.dtype != torch.int32:
                raise ValueError("Invalid video optimizer state")
            getattr(stem.opt, key)[:parent.channels].copy_(value)
        stem.opt.refresh()
        stem.w = stem.opt.w
    return (dict(parent_shape=asdict(parent.shape), parent_step=state["step"],
                 original_positions=[i for i, (_, kept) in enumerate(plan) if kept],
                 readins=list(readins(child.shape.depth, child.shape.banks)),
                 carried_adam_tensors=len(retained), fresh_adam_tensors=len(cids)-len(retained)), current)


def video_predictions(model, stem, x):
    """Evaluate a short real context, checking every integer at every projection."""
    from video_linear import Linear
    op = Linear(stem.video, verify=True, groups=4, native=True, tight=True)
    try:
        y = stem.forward(model.codes(x))
        z = model(x, y, proj=op, head=op)
        op.check()
        stats = op.stats()
        if stats["linear_projections"] != 4*model.shape.depth+model.shape.banks+1 or \
                stats["linear_checked"] != stats["linear_outputs"]:
            raise ArithmeticError("Missing hardware projections")
        return z, stats
    finally:
        op.close()
        op.cache.clear()


def start(path, recipe, model, stem, opt, panel, *, projections=False):
    """Expand a complete state and require bitwise identity on real validation inputs."""
    import torch
    from folio import Folio, Shape
    from novel import log
    from video_linear import Linear
    state = torch.load(path, map_location="cpu", weights_only=True)
    compatible(state["recipe"], recipe)
    old = Shape(**state["recipe"]["shape"])
    # Reuse the loaded CPU tensors, avoiding a second initialized parent copy.
    with torch.device("meta"):
        source = Folio(old)
    # The sine and cosine tables are non-persistent buffers. Shapes except
    # depth and bank count are identical, so reuse the child's tables.
    source.load_state_dict(state["model"], assign=True)
    source.table, source.short_table = model.table, model.short_table
    meta, moments = migrate(source, model, stem, opt, state)
    with path.open("rb") as stream:
        meta["parent_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    meta["parent_name"] = path.name
    rng = state["rng"]
    original_w = (state["master"].cuda()/stem.opt.factor).round().to(torch.int8)
    del state
    source.cuda().eval()
    model.eval()
    with torch.no_grad():
        x = panel[::recipe["valid_per_book"], :-1]
        a = stem.forward(model.codes(x))
        b = stem.reference().forward(model.codes(x))
        if not torch.equal(a, b):
            raise ArithmeticError("Expanded video branch differs from CUDA")
        # Verify the original video path independently, including its history.
        from folio_video import FolioStem
        old_stem = FolioStem(None, weight=original_w, banks=old.banks)
        z = old_stem.forward(source.codes(x))
        if not torch.equal(a[:, :, :source.channels], z):
            raise ArithmeticError("The original causal video features changed")
        checks = []
        for mode in ("fp32", "bf16", "int8"):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode == "bf16"):
                def logits(m, h):
                    if mode == "int8":
                        ref = Linear(bits=8)
                        return m(x, h, proj=ref, head=ref)
                    return m(x, h)
                before = logits(source, z)
                after = logits(model, a)
                if not torch.equal(before, after) or not torch.isfinite(after).all():
                    raise ArithmeticError(f"Depth expansion changed {mode} predictions")
                checks.append(dict(mode=mode, logits=after.numel(), max_abs=0.))
                del before, after
        if projections:
            old_stem.video = stem.video
            before, parent_stats = video_predictions(source, old_stem, x[:, 17:19])
            after, child_stats = video_predictions(model, stem, x[:, 17:19])
            if not torch.equal(before, after) or not torch.isfinite(after).all():
                raise ArithmeticError("Depth expansion changed NVENC predictions")
            checks.append(dict(mode="nvenc", logits=after.numel(), max_abs=0.,
                               parent=parent_stats, child=child_stats))
        stem.video.check()
    del source
    torch.cuda.empty_cache()
    # Load the moments after the parent and its packed projections are freed.
    opt.load_state_dict(moments)
    torch.cuda.set_rng_state(rng)
    log(stage="expanded", **meta, checks=checks, video_features=a.numel(), errors=0)
    return meta


def preview(args):
    """Exercise expansion on a retained training state without writing a child."""
    from contextlib import ExitStack
    from pathlib import Path
    import torch
    from board_guard import Isolated
    from folio import Folio, Shape
    from folio_video import FolioStem, Pair
    from novel import log
    from train_folio import optimizer, validation_panel
    torch.manual_seed(67049)
    torch.set_float32_matmul_precision("highest")
    if args.budget:
        mem = torch.cuda.get_device_properties(0).total_memory
        if torch.cuda.mem_get_info()[0] < (args.budget+2048)*2**20:
            raise RuntimeError("Insufficient headroom for a concurrent preview")
        torch.cuda.set_per_process_memory_fraction(args.budget*2**20/mem)
    data = Path("work/shelf")
    recipe = dict(batch=32, seed=67049, valid_per_book=1,
                  tokenizer=hashlib.sha256((data/"prose.model").read_bytes()).hexdigest(),
                  corpus=hashlib.sha256((data/"index.json").read_bytes()).hexdigest())
    with ExitStack() as stack:
        board = Isolated(exclusive=False)
        stack.callback(board.close)
        initial = board.check()
        shape = Shape(depth=args.depth, banks=args.banks)
        panel = validation_panel(data, shape.window, 1)
        model = Folio(shape).cuda()
        stem = FolioStem(Pair(stack, True), shape.channels, banks=shape.banks)
        opt = optimizer(model, .0002)
        meta = start(Path(args.parent), recipe, model, stem, opt, panel, projections=True)
        if len(opt.state) != meta["carried_adam_tensors"]:
            raise ValueError("Adam moment count differs")
        log(stage="preview", parameters=sum(p.numel() for p in model.parameters())+stem.w.numel(),
            depth=shape.depth, banks=shape.banks, initial=initial, end=board.check(),
            peak_MiB=torch.cuda.max_memory_allocated()/2**20, errors=0, **stem.video.stats())


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", required=True)
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--banks", type=int, required=True)
    p.add_argument("--budget", type=int, help="Optional memory limit for PyTorch, MiB")
    preview(p.parse_args())
