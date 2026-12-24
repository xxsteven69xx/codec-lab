"""Create immutable, paired video-LLM timing trials and their decision record."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import tower


ROOT = tower.ROOT
LAB = ROOT/"experiments"
BASE = dict(model="novel.npz", mode="video", parallel=False, groups=1, bits=8, tight=False, native=False,
            input=8, decode=6, temperature=.78, trials=7)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def interval(x, y):
    """Ratio of medians; resample the same prompt indices for both variants."""
    assert len(x) == len(y)
    ids = np.random.default_rng(71830).integers(0, len(x), (16384, len(x)))
    ratios = np.median(np.asarray(x)[ids], 1)/np.median(np.asarray(y)[ids], 1)
    return [float(k) for k in np.percentile(ratios, [2.5, 97.5])]


def compare(left, mid, right, metric="decode"):
    controls = (left, right)
    metrics = ("decode", "prefill")
    result = {}
    for name in metrics:
        x = [r[name] for r in mid["rows"]]
        result[name] = [dict(gain=mid["medians"][name]/c["medians"][name],
                             ci95=interval(x, [r[name] for r in c["rows"]])) for c in controls]
    other = next(k for k in metrics if k != metric)
    changed = [k for k in mid["config"] if k != "name" and mid["config"][k] != left["config"][k]]
    if len(changed) != 1:
        raise ValueError("Each experiment changes one variable")
    if left["config"]["sha256"] != right["config"]["sha256"] or \
            [r["ids"] for r in left["rows"]] != [r["ids"] for r in right["rows"]]:
        raise ArithmeticError("Controls disagree")
    same = [r["ids"] for r in left["rows"]] == [r["ids"] for r in mid["rows"]]
    if not same and changed[0] not in ("bits", "mode"):
        raise ArithmeticError("A lossless configuration changed the sequence")
    faster = all(c["gain"] > 1 and c["ci95"][0] > 1 for c in result[metric])
    stable = all(c["gain"] >= .97 for c in result[other])
    verdict = "keep" if faster and stable else "reject"
    if verdict == "keep" and changed[0] in ("bits", "mode"):
        verdict = "quality gate"
    return dict(changed=changed[0], metric=metric, match=same, comparison=result, verdict=verdict)


def experiment(args):
    if not re.fullmatch("[a-z0-9-]+", args.name):
        raise ValueError("Use a new lowercase run name")
    root = LAB/"configs"
    root.mkdir(exist_ok=True, parents=True)
    (LAB/"raw").mkdir(exist_ok=True)
    if args.control:
        control = json.loads((root/(args.control+".json")).read_text())
        control.pop("name")
    else:
        control = BASE.copy()
    for name in ("model", "input", "trials", "decode"):
        v = getattr(args, name)
        if v is not None:
            control[name] = v
    if not 6 <= control["trials"] <= 9:
        raise ValueError("Use 6–9 samples")
    if Path(control["model"]).name != control["model"]:
        raise ValueError("Use a model basename")
    model = ROOT/"models"/control["model"]
    control.update(sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    if args.key not in ("mode", "parallel", "groups", "bits", "tight", "native"):
        raise ValueError("Unsupported tuning parameter")
    value = json.loads(args.value) if args.key != "mode" else args.value
    if type(value) is not type(control[args.key]) or control[args.key] == value:
        raise ValueError("Provide one typed change")
    candidate = {**control, args.key:value}
    queue = [dict(**cfg, name=args.name+suffix) for cfg, suffix in
             ((control, "-a"), (candidate, ""), (control, "-b"))]
    raw = LAB/"raw"/(args.name+".jsonl")
    if raw.exists() or any((root/(c["name"]+".json")).exists() for c in queue):
        raise FileExistsError("Give this experiment a new --name")
    for c in queue:
        (root/(c["name"]+".json")).write_text(json.dumps(c, indent=2)+"\n")
    start = stamp()
    sources = {f.name:hashlib.sha256(f.read_bytes()).hexdigest()
               for f in [*(ROOT/"tools"/(name+".py") for name in
                         ("bench_story", "climb", "board_guard", "novel", "prose_eval",
                          "resident", "video_linear", "video_train")),
                         ROOT/"src/resident.cpp", ROOT/"src/layout.cu"]}
    tower.put(*(ROOT/"tools"/f"{n}.py" for n in ("bench_story", "board_guard", "novel",
                                                   "prose_eval", "video_linear")))
    record = dict(start=start, experiment=args.name, source_sha256=sources, raw=str(raw.relative_to(LAB)))
    try:
        with raw.open("xb") as out:
            tower.container("python3", "-u", "bench_story.py", json.dumps(queue, separators=(",", ":")),
                            stdout=out, timeout=args.timeout)
        a, c, b, complete = map(json.loads, raw.read_text().splitlines())
        if complete["phase"] != "completed" or complete["isolation"]["max_clients"] != 1:
            raise RuntimeError("Missing clean completion")
        record.update(**compare(a, c, b, args.metric), medians=[r["medians"] for r in (a, c, b)])
        print(json.dumps({k:v for k, v in record.items() if k != "source_sha256"}, indent=2))
    except Exception as e:
        record.update(verdict="invalid", reason=type(e).__name__)
        raise
    finally:
        record.update(end=stamp())
        with (LAB/"ledger.jsonl").open("a") as f:
            f.write(json.dumps(record)+"\n")
        with (LAB/"PLAN.md").open("a") as f:
            f.write(f"\n### {start[:16].replace('T',' ')} · {args.name}\n\n")
            f.write(f"`{args.key}`: {control[args.key]} → {value}. ")
            if "medians" in record:
                m = record["medians"]
                f.write("Decode (tokens/s) "+" / ".join(f"{r['decode']:.3f}" for r in m)+
                        "; first token (ms) "+" / ".join(f"{r['ttft_ms']:.2f}" for r in m)+
                        f". {control['trials']} trials per condition. ")
                if record["verdict"] == "reject":
                    f.write("Gain uncertain or other metric fell over 3%. ")
                else:
                    f.write("Beat both controls within the paired test. ")
            f.write(f"Decision: **{record['verdict']}**. [Measurements]({record['raw']}).\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("key")
    p.add_argument("value")
    p.add_argument("--control")
    p.add_argument("--model")
    p.add_argument("--input", type=int)
    p.add_argument("--trials", type=int)
    p.add_argument("--decode", type=int)
    p.add_argument("--metric", choices=("decode", "prefill"), default="decode")
    p.add_argument("--timeout", type=int, default=1800)
    experiment(p.parse_args())
