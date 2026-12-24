"""Controller for reproducible segmented training of the larger language model."""
import argparse
import json
from pathlib import Path
import re
import sys

import tower


def snapshot(name):
    """Freeze an exported preview while the trainer keeps replacing its best file.

    The trainer publishes by atomic rename, so a hard link selects one
    complete export. It never reads or changes a live optimizer checkpoint.
    """
    if not re.fullmatch("[a-z0-9-]+", name):
        raise ValueError("Invalid run identifier")
    selected = tower.run("python3", "-c", """
import os, sys, numpy as np
from pathlib import Path
name = sys.argv[1]
p = Path('work')/(name+'.npz')
if p.is_symlink() or not p.is_file():
    raise ValueError('No model export')
tmp = p.with_name('preview-link-'+str(os.getpid())+'.npz')
os.link(p, tmp)
try:
    with np.load(tmp, allow_pickle=False) as f:
        step = int(f['step'])
    out = tmp.with_name(name+'-'+str(step)+'-eval.npz')
    if not out.exists():
        os.link(tmp, out)
    elif out.is_symlink() or not out.samefile(tmp):
        raise FileExistsError(out)
    print(step)
finally:
    tmp.unlink()
""", name, capture_output=True, text=True)
    step = int(selected.stdout)
    dest = tower.ROOT/"build"/f"{name}-{step}-eval.npz"
    if dest.exists():
        raise FileExistsError(dest)
    tower.fetch(dest.name, dest)
    tower.put(dest)
    return dest


def retain(name, step):
    """Keep an immutable snapshot before a new segment atomically replaces state."""
    if not re.fullmatch("[a-z0-9-]+", name) or int(step) <= 0:
        raise ValueError("Invalid run identifier")
    records = list(map(json.loads, (tower.ROOT/"results"/(name+"-train.jsonl")).read_text().splitlines()))
    if records[-1].get("stage") != "done" or records[-1]["step"] != step or records[-1]["errors"]:
        raise ValueError("No confirmed end of segment at the requested step")
    snapshot = f"{name}-{step}"
    tower.run("python3", "-c", """
import os, sys
from pathlib import Path
for suffix in ('-state.pt', '.npz'):
    src, dest = (Path('work')/(name+suffix) for name in sys.argv[1:])
    if src.is_symlink() or not src.is_file():
        raise FileNotFoundError(src)
    if not dest.exists():
        os.link(src, dest)
    elif not dest.samefile(src):
        raise FileExistsError(dest)
    print('Retained', dest, src.stat().st_size, 'bytes')
""", name, snapshot)
    return snapshot


def launch(args):
    if not re.fullmatch("[a-z0-9-]+", args.name):
        raise ValueError("Use a simple run name")
    root = tower.ROOT
    log = root/"results"/(args.name+"-train.jsonl")
    partial = root/"build"/(args.name+"-segment.jsonl")
    checkpoint = "work/"+args.name+"-state.pt"
    model = args.name+".npz"
    if not args.resume and (log.exists() or (root/"models"/model).exists()):
        raise FileExistsError("Choose a new run name or resume the existing run")
    if args.grow_from and (args.resume or not re.fullmatch("[a-z0-9-]+", args.grow_from)
                           or args.name == args.grow_from):
        raise ValueError("Give expansion a different, simple name and a single parent")
    tower.put(*(root/"tools"/(name+".py") for name in
                ("folio", "folio_video", "growth", "novel", "train_folio", "board_guard", "benchmark",
                 "video_train", "resident", "prose_eval", "validate_story", "video_linear", "book_windows")))
    cmd = ["python3", "-u", "train_folio.py", "--out", "work/"+model, "--state", checkpoint,
           "--batch", str(args.batch), "--micro", str(args.micro), "--steps", str(args.steps),
           "--interval", str(args.interval), "--save-every", str(args.save_every),
           "--sample-every", str(args.sample_every), "--lr", str(args.lr), "--seed", str(args.seed),
           "--channels", str(args.channels), "--warmup", str(args.warmup), "--plateau", str(args.plateau)]
    if args.resume:
        cmd.extend(["--resume", checkpoint])
    if args.grow_from:
        cmd.extend(["--grow-from", "work/"+args.grow_from+"-state.pt"])
        if not args.cuda:
            cmd.append("--verify-expansion")
    if args.cuda:
        cmd.append("--cuda")
    if args.graph:
        cmd.append("--graph")
    for attr in ("depth", "banks", "stem_lr"):
        if getattr(args, attr) is not None:
            cmd.extend(["--"+attr.replace("_", "-"), str(getattr(args, attr))])
    if args.stop_step:
        cmd.extend(["--stop-step", str(args.stop_step)])
    if not args.pipeline:
        cmd.append("--no-pipeline")
    if not args.isolated:
        cmd.append("--no-isolated")
    records = []
    try:
        with partial.open("wb") as stream:
            tower.container(*cmd, stdout=stream, timeout=args.timeout)
    finally:
        with log.open("ab") as out:
            for line in partial.read_bytes().splitlines():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
                out.write(line+b"\n")
    if records[-1]["stage"] != "done" or records[-1]["errors"]:
        raise RuntimeError("Training did not complete successfully")
    preview = args.stop_step and args.stop_step < args.steps
    dest = root/("build" if preview else "models")/model
    tower.fetch(model, dest)
    if not preview or args.stage_preview:
        tower.put(dest)
    progress = [r for r in records if r["stage"] == "progress"]
    print(next(r for r in records if r["stage"] == "init"))
    print([(r["step"], round(r["valid"]["nll"], 4), int(r["tokens_sec"]))
           for r in progress if r["step"]%args.save_every == 0][-8:])
    print(progress[-1])
    samples = [r for r in records if r["stage"] == "sample"]
    if samples:
        print(samples[-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="folio")
    p.add_argument("--snapshot", action="store_true", help="Stage an immutable copy of the current preview and exit")
    p.add_argument("--steps", type=int, default=220000)
    p.add_argument("--stop-step", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--grow-from", help="Run name of an earlier full training state on Tower")
    p.add_argument("--cuda", action="store_true", help="Train the codec path via integer operations on CUDA")
    p.add_argument("--graph", action="store_true", help="Replay the transformer body with a CUDA graph")
    p.add_argument("--depth", type=int)
    p.add_argument("--banks", type=int)
    p.add_argument("--stem-lr", type=float)
    p.add_argument("--stage-preview", action="store_true")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--interval", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=4000)
    p.add_argument("--sample-every", type=int, default=8000)
    p.add_argument("--lr", type=float, default=.00055)
    p.add_argument("--warmup", type=int, default=1400)
    p.add_argument("--plateau", type=float, default=.28)
    p.add_argument("--seed", type=int, default=67049)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--isolated", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--timeout", type=int, default=36000)
    args = p.parse_args()
    if args.snapshot:
        print(snapshot(args.name))
    else:
        launch(args)
