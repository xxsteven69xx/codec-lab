"""Replay the experiments against real hardware. Preserve the original evidence."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import stage
import tower


ROOT = tower.ROOT
OUT = ROOT/"build/replay"


def run(name, *command, cuda=True, timeout=600):
    print(f"Running {name} …", flush=True)
    fn = tower.container if cuda else tower.run
    response = fn(*command, timeout=timeout, stdout=subprocess.PIPE)
    rows = [json.loads(s) for s in response.stdout.splitlines() if s.strip()]
    if not rows:
        raise RuntimeError(f"{name} produced no results")
    (OUT/(name+".jsonl")).write_bytes(response.stdout)
    return rows


def golden(name):
    return list(map(json.loads, (ROOT/"results"/(name+".jsonl")).read_text().splitlines()))


def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def hevc():
    stage.hevc()
    original = run("hevc-direct", "python3", "hevc_direct.py", cuda=False)
    require(sum(r["bytes"] for r in original) == 393216 and all(r["different"] == 0 for r in original),
            "Direct HEVC did not match FFmpeg")
    different = run("hevc-arithmetic", "python3", "hevc_direct.py", "--arithmetic", cuda=False)
    require(len(different) == 5 and all(r["errors"] == 0 for r in different), "HEVC arithmetic mismatch")


def gpu():
    stage.stage("full")
    caps = run("caps", "./caps", cuda=False)
    print(caps[0], flush=True)
    require(any(r.get("encode") == "h264" and r["me_only"] for r in caps), "Missing H.264 ME")
    tests = run("gpu-checks", "python3", "-u", "gpu_checks.py")
    require(len(tests) == 12 and all(r["errors"] == 0 for r in tests), "GPU tests failed")
    require(tests[1]["checked_av1_values"] == 2*256**3, "Incomplete AV1 arithmetic test")
    lesson = run("lesson", "python3", "lesson.py")[0]
    require(lesson["sha256"] == golden("lesson")[0]["sha256"], "Training replay produced different weights")
    for model in ("mnist", "robust", "video", "tricodec"):
        if not (ROOT/f"models/{model}.npz").is_file():
            raise FileNotFoundError(model+".npz")
        learned = model in ("video", "tricodec")
        tag, threshold = ("learned", "107") if learned else ("blur", "100")
        name = model+"-test"
        scores = run(name, "python3", "gpu_digits.py", "--test", "--model", model+".npz",
                     "--threshold", threshold, "--filters", tag, "none")
        baseline = {r["run"]: r["correct"] for r in golden(name) if "run" in r}
        values = {r["run"]: r["correct"] for r in scores if "run" in r}
        print(name, values, flush=True)
        require(values == baseline and len(values) == 4, "Accuracy changed: "+model)
        require(all(r["n"] == 10000 and r["verified_outputs"] == 2660000 for r in scores[:-1]),
                "Incomplete verification")
        if learned:
            require(values["learned-clean"] > 9500 and values["learned-noisy"] > 9500, "Below target")
            verify = run(model+"-verify", "python3", "learned.py", "--model", model+".npz", "--test")
            require(all(r["pixel_errors"]+r["integer_errors"]+r["logit_errors"] == 0 for r in verify[:2]),
                    "Verification failure")
    run("lm-check", "python3", "language.py", "check")
    catalog = json.loads((ROOT/"models/stories.json").read_text())
    for name, meta in catalog["models"].items():
        args = ["python3", "prose_eval.py", "check", "--model", name+".npz"]
        if meta["memory"]:
            args.extend(["--memory", meta["memory"]["file"]])
        for mode, length in (("hybrid", 64), ("video", 4)):
            options = ["--native", "--tight", "--groups", "4"] if mode == "video" else []
            records = run(name+"-"+mode+"-check", *args, "--mode", mode, "--length", str(length), *options)
            require(records[0]["sha256"] == meta["sha256"] and records[-2]["checked_tokens"] == length,
                    "Incomplete generation replay: "+name)
            require(mode != "video" or records[-2]["linear_checked"] > 0, "Dense projection checks missing")
    folio = catalog["models"].get("folio", {})
    if (folio.get("memory") or {}).get("file") == "folio-conditional.npz":
        rolling = run("rolling-checks", "python3", "rolling_checks.py")
        require(len(rolling) == 3 and rolling[-1]["checked_tokens"] == 12, "Incomplete rotary replay")
    subprocess.run([sys.executable, "tools/demo.py", "--smoke", "--staged"], check=True)


def explore():
    import check_av1
    import check_tile
    check_av1.run(OUT/"filters.jsonl")
    check_tile.run(OUT/"tile-check.jsonl")
    for codec, preset in [("h264", "1"), ("h264", "3"), ("h264", "7"), ("hevc", "3")]:
        measures = run(f"measure-{codec}-p{preset}", "./measure", codec, preset, cuda=False)
        if codec == "h264":
            require(sum(r.get("eq_satd4", 0) for r in measures) == 3072, "Aligned costs changed")
    toy = run("toy", "python3", "-u", "toy.py")
    require(all(not r["errors"] for r in toy[:4]), "Unexpected motion on the selected quantizer")
    require(not any(r.get("unflagged_errors") for r in toy), "Unflagged dot-product errors")
    run("benchmark", "python3", "-u", "benchmark.py")
    run("bench-learning", "python3", "-u", "bench_learning.py")
    run("overlap", "python3", "-u", "overlap.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["all", "gpu", "hevc"])
    args = p.parse_args()
    if Path.cwd() != ROOT:
        p.error(f"Run from {ROOT}")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.suite in ("gpu", "all"):
        gpu()
    if args.suite == "all":
        explore()
    if args.suite in ("hevc", "all"):
        hevc()
    print("Passed. Replay records:", OUT)
