"""Check an all-projection NVENC training run against its exact CUDA product control.

Both arms use real video features and the AV1 optimizer. The controller keeps
one delta archive only after every step and the final archives agree. All
training and validation passages remain on Tower.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import run_suite
import tower


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(a, b, sha, steps):
    if len(a) != steps+2 or len(b) != len(a) or a[0]["control"] or not b[0]["control"]:
        raise ArithmeticError("Incomplete video and CUDA controls")
    for key in ("tokens", "seed", "lr", "projection_weights", "projections", "offset",
                "training_file", "sequential", "validation_before", "base"):
        if a[0][key] != b[0][key]:
            raise ArithmeticError(f"Mismatch between controls: {key}")
    if a[0]["base"] != sha or a[-1]["sha256"] != b[-1]["sha256"]:
        raise ArithmeticError("Checkpoint or delta archive mismatch")
    for i, (x, y) in enumerate(zip(a[1:-1], b[1:-1], strict=True), 1):
        for key in ("step", "loss_before", "loss_after", "validation_after", "changed", "changed_layers",
                    "logits_checked", "nvdec_momentum_values", "nvdec_update_values"):
            if x[key] != y[key]:
                raise ArithmeticError(f"Step {i} disagreed on {key}")
        if x["step"] != i or x["changed"] <= 0 or x["logits_checked"] != 8192*a[0]["tokens"]:
            raise ArithmeticError("No changes or incomplete verification")
        if x["gradient_integers"] != i*a[0]["projection_weights"] or \
                x["nvdec_update_values"] < x["gradient_integers"]:
            raise ArithmeticError("Missing weight updates")
        for phase in ("forward", "backward", "gradient"):
            if x[phase+"_products"] != i*a[0]["projections"] or x[phase+"_blocks"] <= 0:
                raise ArithmeticError("Missing NVENC projections or derivatives")
        if y["projection_submissions"] or any(r[k] for r in (x, y) for k in ("video_errors", "projection_errors")):
            raise ArithmeticError("Invalid control or incorrect hardware arithmetic")


def main(a):
    root = tower.ROOT
    for name in (a.model, a.label, a.overlay):
        if not re.fullmatch("[a-z0-9-]+", name):
            raise ValueError("Use simple run and model names")
    if a.overlay == a.model or a.overlay+"-control" == a.model:
        raise ValueError("Use a separate name for the overlay")
    base = root/"models"/(a.model+".npz")
    sha = digest(base)
    dest = root/("models" if a.save else "build/replay")/(a.overlay+".npz")
    names = [a.label, a.label+"-control", a.label+"-check", a.label+"-validation"]
    if a.save and (dest.exists() or any((root/"results"/(name+".jsonl")).exists() for name in names)):
        raise FileExistsError("Refusing to overwrite a saved run")
    tower.put(*(root/"tools"/(k+".py") for k in (
        "full_step", "video_train", "video_linear", "novel", "prose_eval", "folio", "folio_video", "growth",
        "board_guard", "benchmark")))
    data = "work/prose" if a.model == "novel" else "work/shelf"
    args = ["full_step.py", "--model", base.name, "--data", data, "--lr", str(a.lr), "--steps", str(a.steps),
            "--tokens", str(a.tokens), "--offset", str(a.offset), "--native"]
    if a.steps > 1:
        args.append("--sequential")
    if a.isolated:
        args.append("--isolated")
    if a.budget:
        args.extend(["--budget", str(a.budget)])
    video, control = (run_suite.run(names[i], *args, "--out", "work/"+a.overlay+suffix+".npz",
                                    *(["--control"] if i else []), timeout=a.timeout)
                      for i, suffix in enumerate(("", "-control")))
    compare(video, control, sha, a.steps)
    replay = root/"build"/"replay"/dest.name
    tower.fetch(replay.name, replay)
    if digest(replay) != video[-1]["sha256"]:
        raise ArithmeticError("Transferred overlay differs")
    # Use the verified work/ archive directly. No model is installed until the
    # complete hardware path with these deltas has also passed generation.
    test = ["--model", base.name, "--adapt", "work/"+replay.name, "--data", data]
    checked = run_suite.run(names[2], "prose_eval.py", "check", "--mode", "video", *test, "--native",
                            "--tight", "--groups", "4", "--length", "8", timeout=a.timeout)
    val = run_suite.run(names[3], "prose_eval.py", "score", "--split", "val", "--mode", "quant",
                        "--batch", "4", *test, timeout=a.timeout)
    if checked[-2]["checked_tokens"] != 8 or not checked[-1]["checked"] or \
            val[-2]["targets"] != 258075 or not val[-2]["summary"] or \
            any(rec[0]["sha256"] != sha for rec in (checked, val)):
        raise ArithmeticError("Incomplete adapted-model checks")
    if a.save:
        replay.replace(dest)
        tower.put(dest)
        for name in names:
            record = name+".jsonl"
            (root/"results"/record).write_bytes((root/"build"/"replay"/record).read_bytes())
    print(json.dumps(dict(model=a.model, steps=a.steps, tokens=a.tokens*a.steps,
                          projections=video[0]["projections"], sha256=video[-1]["sha256"],
                          loss_changes=[(r["loss_before"], r["loss_after"]) for r in video[1:-1]],
                          changed=[r["changed"] for r in video[1:-1]],
                          video_s=sum(r["step_seconds"] for r in video[1:-1]),
                          control_s=sum(r["step_seconds"] for r in control[1:-1]),
                          isolated=a.isolated, validation_nll=val[-2]["nll"], errors=0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="novel")
    p.add_argument("--label", default="full-step")
    p.add_argument("--overlay", default="story-shift")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--offset", type=int, default=20000)
    p.add_argument("--lr", type=float, default=.35)
    p.add_argument("--budget", type=int)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--isolated", action="store_true")
    p.add_argument("--save", action="store_true")
    main(p.parse_args())
