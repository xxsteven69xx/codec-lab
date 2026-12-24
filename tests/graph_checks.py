"""Verify graphed microbatch training with live data, dropout and video updates."""
import argparse
from contextlib import ExitStack
import gc
import hashlib
from types import SimpleNamespace

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from folio import Folio, Shape
from folio_video import FolioStem, Pair, TensorOps
from novel import log
from train_folio import optimizer, Synchronous, validation


def run(banks, *, graph, hardware, steps=8):
    torch.manual_seed(61413)
    cfg = SimpleNamespace(batch=6, micro=2, pipeline=True, graph=graph)
    shape = Shape(width=banks*256, depth=max(2,banks), inner=512, window=256, banks=banks)
    with ExitStack() as stack:
        stack.enter_context(sdpa_kernel(SDPBackend.MATH))
        video = Pair(stack, True) if hardware else TensorOps()
        model = Folio(shape).cuda()
        stem = FolioStem(video, shape.channels, banks=banks)
        opt = optimizer(model, .0004)
        train = Synchronous(model, stem, opt, cfg)
        digests = []
        for i in range(steps):
            model.train()
            for group in opt.param_groups:
                group["lr"] = .0004*(steps-i)/steps
            batch = torch.randint(4, 8192, (cfg.batch, 257), device="cuda")
            loss, norm = train(batch, .5*(steps-i)/steps)
            if i == steps-2:
                validation(model, stem, batch, cfg.micro, True)
            video.check()
            if not torch.isfinite(loss+norm):
                raise ArithmeticError("Diverged during training replay")
            tensors = [batch, loss, norm, *model.parameters(), *(p.grad for p in model.parameters()),
                       stem.w, stem.opt.master, stem.opt.velocity]
            for state in opt.state.values():
                tensors.extend(state.values())
            tensors.append(torch.cuda.get_rng_state())
            h = hashlib.sha256()
            for t in tensors:
                h.update(t.detach().cpu().numpy().tobytes())
            digests.append(h.hexdigest())
        if (train.body is not None) != graph or not (stem.opt.initial != stem.opt.master).any():
            raise ArithmeticError("Missing graph capture or optimizer work")
        observed = video.stats()
        if hardware and not all(observed.get(k) for k in ("checked_matrix_outputs", "checked_hevc_values",
                                                          "checked_av1_values", "nvdec_update_values")):
            raise ArithmeticError("Missing codec operations")
        log(test="body", banks=banks, graph=graph, hardware=hardware, sha256=digests[-1],
            warmup=3, steps=steps, microbatches=steps*cfg.batch//cfg.micro, last_loss=loss.item(),
            rng=True, optimizer=True, gradients=True, errors=0, counters=observed)
        return digests


def main(a):
    torch.set_float32_matmul_precision("highest")
    for banks in a.banks:
        control = run(banks, graph=False, hardware=False)
        for hardware in ([False] if a.cuda_only else [False, True]):
            actual = run(banks, graph=True, hardware=hardware)
            for i, (lhs, rhs) in enumerate(zip(control, actual, strict=True)):
                if lhs != rhs:
                    raise ArithmeticError(f"State mismatch at step {i+1}, banks={banks}, hardware={hardware}")
            gc.collect()
            torch.cuda.empty_cache()
    log(test="comparison", banks=a.banks, peak_MiB=torch.cuda.max_memory_allocated()/2**20,
        replayed_microbatches=len(a.banks)*(1 if a.cuda_only else 2)*15, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda-only", action="store_true")
    p.add_argument("--banks", type=int, nargs="+", default=[1, 2, 3])
    main(p.parse_args())
