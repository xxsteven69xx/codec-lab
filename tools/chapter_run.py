"""Fit a short-term memory on CUDA, then replay and qualify it on the video engines."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np

import run_suite
import tower


def report(label, rows):
    r = rows[-1]
    print(label, {k:round(r[k], 6) for k in ("base", "nll", "delta", "perplexity", "mean_gate", "targets")},
          flush=True)


def qualify(rows, control):
    if rows[-1]["targets"] != 258075 or not rows[-1]["summary"] or \
            set(r["book"] for r in rows if "book" in r) != {"10029", "2641", "289"}:
        raise ArithmeticError("Incomplete validation set")
    if rows[-1]["delta"] > -.005 or max(r["delta"] for r in rows if "book" in r) > .005:
        raise ArithmeticError("Validation improvements are insufficient")
    for a, b in zip(rows[1:], control[1:], strict=True):
        if a.get("book") != b.get("book") or a["targets"] != b["targets"] or \
                max(abs(a[k]-b[k]) for k in ("nll", "base", "mean_gate")) > 2.e-6:
            raise ArithmeticError("Video and CUDA validation results differ")
    if not rows[-1]["video"].get("checked_matrix_outputs") or not rows[-1]["video"].get("checked_hevc_values") \
            or not rows[-1]["video"].get("checked_av1_values"):
        raise ArithmeticError("Missing video memory checks")


def main(a):
    root = tower.ROOT
    for part in (a.model, a.label):
        if not re.fullmatch("[a-z0-9-]+", part):
            raise ValueError("Use simple run and model names")
    if a.label == a.model:
        raise ValueError("Use a unique memory label")
    args = ["--model", a.model+".npz", "--data", "work/prose" if a.model == "novel" else "work/shelf"]
    if a.preview and a.install:
        raise ValueError("A preview can be evaluated but cannot be installed")
    base = root/("build" if a.preview else "models")/(a.model+".npz")
    archive = root/"build"/(a.label+".npz")
    dest = root/"models"/archive.name
    with base.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    tower.put(*(root/"tools"/(name+".py") for name in (
        "novel", "prose_eval", "folio", "folio_video", "growth", "video_train", "video_linear",
        "chapter", "train_chapter", "story_probes", "validate_story", "book_windows")), root/"tests/chapter_checks.py")
    budget = ["--budget", str(a.budget)] if a.budget else []
    if a.train:
        if (root/"results"/(a.label+".jsonl")).exists() and a.save:
            raise FileExistsError("A training run with this label already exists")
        out = "work/"+archive.name
        r = run_suite.run(a.label, "train_chapter.py", "train", "--cuda", *args,
                          "--batch", str(a.batch), "--capacity", str(a.capacity), "--length", str(a.length),
                          "--lr", str(a.lr), "--steps", str(a.steps), "--interval", str(a.interval),
                          "--queries", str(a.queries), *(["--conditional"] if a.conditional else []),
                          *(["--neighborhood"] if a.neighborhood else []),
                          *(["--disjoint"] if a.disjoint else []),
                          "--out", out, *budget, save=a.save, timeout=a.timeout)
        if r[0]["sha256"] != sha or r[-1]["stage"] != "done":
            raise ArithmeticError("Unexpected base model or training failure")
        tower.fetch(archive.name, archive)
    if not archive.is_file() and dest.is_file():
        archive = dest
    with np.load(archive, allow_pickle=False) as f:
        if str(f["base"]) != sha:
            raise ValueError("Incompatible base checkpoint")
        conditional = str(f["arch"]) != "chapter1"
        neighborhood = str(f["arch"]) == "chapter3"
        disjoint = str(f["arch"]) == "chapter4"
        print(a.label, "selected step", int(f["step"]), "capacity", int(f["capacity"]), flush=True)
    tower.put(archive)
    mem = ["--memory", archive.name]
    calc = ["train_chapter.py", "score", *args, *mem, "--length", str(a.score_length or min(2048, a.length)), *budget]
    prefix = a.label+"-"
    control_path = root/"results"/(prefix+"validation.jsonl")
    if not a.train and control_path.is_file():
        control = list(map(json.loads, control_path.read_text().splitlines()))
        if control[-1]["memory"] != hashlib.sha256(archive.read_bytes()).hexdigest():
            raise ArithmeticError("Memory changed since validation")
    else:
        control = run_suite.run(prefix+"validation", *calc, "--cuda", save=a.save)
    report("CUDA", control)
    if a.fit_only:
        return
    checks = run_suite.run(prefix+"checks", "chapter_checks.py", "--model", base.name, *mem,
                           *(["--conditional"] if conditional else []),
                           *(["--neighborhood"] if neighborhood else []), *(["--disjoint"] if disjoint else []),
                           save=a.save)
    if len(checks) != 7 or sum(r.get("checked_tokens", 0) for r in checks) != 96:
        raise ArithmeticError("Incomplete memory verification")
    real = run_suite.run(prefix+"hardware", *calc, save=a.save)
    qualify(real, control)
    report("Video", real)
    probes = run_suite.run(prefix+"probes", "story_probes.py", "--model", base.name, *mem,
                           "--fill", "0", "96", "208", "448", "896", save=a.save)
    print("Probes", [(r["probe"], r["intervening_tokens"], r["correct"], r["both"])
                     for r in probes if "probe" in r], flush=True)
    sample = run_suite.run(prefix+"continuations", "validate_story.py", "samples", "--model", base.name,
                           *mem, save=a.save)
    print("Repeated 4-grams", [r["repeated_fourgrams"] for r in sample[1:]], flush=True)
    dense = run_suite.run(prefix+"dense", "prose_eval.py", "check", "--model", base.name, *mem,
                          "--mode", "video", "--native", "--tight", "--groups", "4", "--length", "6",
                          save=a.save)
    if dense[-2]["checked_tokens"] != 6 or not dense[-2].get("linear_checked"):
        raise ArithmeticError("Missing dense projection checks")
    print("Dense replay", dense[-2]["linear_checked"], "integers checked", flush=True)
    if a.install and archive != dest:
        if dest.exists() or not a.save:
            raise ValueError("Save the evidence before installing new weights; a previous model is preserved")
        shutil.copyfile(archive, dest)
        print("Installed", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="novel")
    p.add_argument("--preview", action="store_true", help="Use a staged checkpoint from build/ for research")
    p.add_argument("--label", required=True)
    p.add_argument("--train", action="store_true", help="Fit on CUDA, otherwise use the named checkpoint")
    p.add_argument("--fit-only", action="store_true", help="Defer the video replay and installation")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--score-length", type=int, help="Independent evaluation chunk size")
    p.add_argument("--capacity", type=int, default=1024)
    p.add_argument("--conditional", action="store_true")
    p.add_argument("--neighborhood", action="store_true")
    p.add_argument("--disjoint", action="store_true")
    p.add_argument("--queries", type=int, default=0)
    p.add_argument("--steps", type=int, default=3200)
    p.add_argument("--interval", type=int, default=160)
    p.add_argument("--lr", type=float, default=1.2)
    p.add_argument("--budget", type=int)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--install", action="store_true")
    p.add_argument("--save", action="store_true")
    main(p.parse_args())
