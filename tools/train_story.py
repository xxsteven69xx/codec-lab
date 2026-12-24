"""Run the large corpus training schedule and collect a checkpoint atomically."""
import argparse
import json

import tower


def train(args):
    root = tower.ROOT
    tower.put(*(root/"tools"/f"{name}.py" for name in ("novel", "video_train", "resident", "codec")))
    stem = args.name
    log = root/"results"/(stem+"-train.jsonl")
    checkpoint = "work/"+stem+"-state.pt"
    if log.exists() and not args.resume:
        raise FileExistsError(f"{log} already exists; choose a new --name or use --resume")
    cmd = ["python3", "-u", "novel.py", "--out", "work/"+stem+".npz", "--steps", str(args.steps),
           "--batch", str(args.batch), "--save-state", checkpoint]
    if args.resume:
        cmd.extend(["--resume", checkpoint])
    if args.stop_step:
        cmd.extend(["--stop-step", str(args.stop_step)])
    tmp = root/"build"/(stem+"-segment.jsonl")
    with tmp.open("wb") as stream:
        try:
            tower.container(*cmd, timeout=36000, stdout=stream)
        finally:
            with log.open("ab") as out:
                for line in tmp.read_bytes().splitlines():
                    try:
                        json.loads(line)
                    except ValueError:
                        continue
                    out.write(line+b"\n")
    model = root/("build" if args.stop_step else "models")/(stem+".npz")
    tower.fetch(stem+".npz", model)
    if not args.stop_step:
        tower.put(model)
    records = list(map(json.loads, tmp.read_text().splitlines()))
    print(records[0])
    print([(r["step"], round(r["val_loss"], 4), round(r["no_stem_loss"], 4)) for r in records
           if "step" in r and r["step"] % 4000 == 0])
    for r in records[-2:]:
        print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="novel")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=48000)
    p.add_argument("--stop-step", type=int)
    args = p.parse_args()
    if not args.name.replace("-", "").isalnum():
        p.error("Use letters, digits and hyphens in the run name.")
    train(args)
