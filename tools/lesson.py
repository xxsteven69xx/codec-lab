"""A bounded, fresh training run for the interactive demo. Never changes saved weights."""
import argparse
from contextlib import ExitStack
import hashlib
import time

import numpy as np
import torch

from codec import local
from digits import log
from gpu_digits import cuda
from train_video_digits import Network


@torch.no_grad()
def lesson(seed, steps, *, rate=1.2):
    if type(steps) is not int or not 1 <= steps <= 214:
        raise ValueError("Choose 1 to 214 training steps")
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    with np.load(local("lesson.npz"), allow_pickle=False) as f:
        inputs = cuda(f["images"])
        targets = cuda(f["labels"]).long()
    if inputs.shape != (8704, 28, 28) or targets.shape != (8704,):
        raise ValueError("Incorrect lesson dataset")
    validation = inputs[8192:], targets[8192:]
    with ExitStack() as stack:
        net = Network(stack, verify=True)
        initial = net.w1.w.clone(), net.w2.w.clone()
        log_steps = {0, 1, 2, 4, 8, 16, 32, 64, 96, 128, 160, 192, steps}
        history = []
        def record(at, loss):
            correct = net.accuracy(*validation)
            history.append(dict(step=at, correct=correct, accuracy=correct/512,
                                loss=loss.item() if loss is not None else None))
        record(0, None)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(steps):
            if i % 32 == 0:
                order = torch.randperm(8192, device="cuda").view(-1, 256)
            idx = order[i%32]
            if i == steps-1:
                net.w1.trace = {}
            loss = net.train(inputs[idx], targets[idx], rate)
            if i+1 in log_steps:
                record(i+1, loss)
        net.v.check()
        elapsed = time.perf_counter()-start
        # Trace an actual first-layer weight whose projected integer changed.
        t = net.w1.trace
        priority = (t["weight"] != t["weight_before"]).int()*256 + (t["master"]-t["master_before"]).abs()
        index = int(priority.flatten().argmax())
        trace = {name: int(a.flatten()[index]) for name, a in t.items()}
        row, col = divmod(index, 768)
        if trace["velocity"] != (trace["left"]+14*trace["velocity_before"]+trace["right"]+8)//16:
            raise ArithmeticError("Wrong NVDEC velocity")
        if trace["master"] != min(56, max(-56, trace["master_before"]+trace["step"])):
            raise ArithmeticError("Wrong NVDEC addition")
        changed = sum(int(torch.count_nonzero(a != b.w)) for a, b in zip(initial, (net.w1, net.w2)))
        master_changed = sum(int(torch.count_nonzero(p.master != p.initial)) for p in (net.w1, net.w2))
        # The hash lets a replay compare the two complete learned matrices.
        weights = torch.cat([p.w.flatten() for p in (net.w1, net.w2)])
        digest = hashlib.sha256(weights.cpu().numpy().tobytes()).hexdigest()
        return dict(backend="nvenc", seed=seed, steps=steps, validation=512, train=8192,
                    examples=steps*256, rate=rate, changed=changed, master_changed=master_changed,
                    parameters=weights.numel(), sha256=digest, history=history, row=row, col=col,
                    trace=trace, errors=net.v.errors.item(), seconds=elapsed, **net.v.stats())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=9201)
    p.add_argument("--steps", type=int, default=32)
    a = p.parse_args()
    log(**lesson(a.seed, a.steps))
