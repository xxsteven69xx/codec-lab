"""Controller for serial language and video measurements in the staged lab."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import tower

ROOT = tower.ROOT


def run(name, *cmd, timeout=1800, save=False):
    output = ROOT/"build"/"replay"
    output.mkdir(exist_ok=True)
    dest = output/(name+".jsonl")
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as out:
        tower.container("python3", "-u", *cmd, stdout=out, timeout=timeout)
    rows = [json.loads(r) for r in tmp.read_text().splitlines() if r.strip()]
    if not rows or any(r.get("errors") or r.get("feature_errors") for r in rows):
        raise ArithmeticError(f"Failed {name}")
    tmp.replace(dest)
    if save:
        evidence = ROOT/"results"/dest.name
        if evidence.exists():
            raise FileExistsError(f"{evidence} exists; retained the new measurements in {dest}")
        evidence.write_bytes(dest.read_bytes())
    return rows


def bench(args):
    results = run("roof", "roof.py", save=args.save)
    print("Hardware", [(r["test"], round(r["median"], 2), r["unit"]) for r in results if "test" in r],
          "ceiling", results[-1]["ideal_video_tokens_sec"], flush=True)
    results = run("folio-checks", "folio_checks.py", save=args.save)
    if len(results) != 10 or len(set(r["sha256"] for r in results if r["test"] == "folio_train")) != 1:
        raise ArithmeticError("Incomplete Folio replay")
    print("Video controls", len(results), "checks, identical updates", flush=True)
    results = run("bench-folio", "bench_folio.py", save=args.save)
    print("Training", [(r["mode"], round(r["tokens_sec"]), round(r["last_loss"], 5),
                         round(r["max_allocated_MiB"])) for r in results if "mode" in r], flush=True)


def quality(args):
    name = args.model
    path = ROOT/"models"/(name+".npz")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    model = ["--model", path.name]
    for key, cmd in (
            ("validation", ["prose_eval.py", "score", "--split", "val", "--verify", "--batch", "8"]),
            ("precision", ["validate_story.py", "precision"]),
            ("probes", ["story_probes.py"]),
            ("samples", ["validate_story.py", "samples"])):
        rows = run(name+"-"+key, *cmd, *model, save=False)
        if rows[0]["sha256"] != digest:
            raise ArithmeticError("Model mismatch")
        if args.save:
            archive = ROOT/"results"/(name+"-"+key+".jsonl")
            if archive.exists():
                raise FileExistsError(archive)
            archive.write_bytes((ROOT/"build"/"replay"/archive.name).read_bytes())
        if key == "validation":
            print("Validation", rows[-2], flush=True)
        if key == "precision":
            print("Activation precision", [(r["activation_bits"], round(r["nll"], 5), round(r["delta"], 5))
                                            for r in rows if "activation_bits" in r], flush=True)
        if key == "probes":
            print("Probes", [(r["probe"], r["intervening_tokens"], r["correct"], r["both"])
                             for r in rows if "probe" in r], flush=True)
        if key == "samples":
            print("Sample", rows[1]["prompt"]+rows[1]["sample"])
            print("Repeated four-grams", [r["repeated_fourgrams"] for r in rows[1:]], flush=True)


def engines(args):
    for name in ("bench_learning", "overlap"):
        rows = run(name.replace("_", "-"), name+".py", save=args.save)
        print([(r["label"], round(r["median_ms"], 4)) for r in rows if "median_ms" in r])
        print(rows[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", choices=("bench", "quality", "engines"), nargs="+")
    parser.add_argument("--model", choices=("novel", "folio"), default="novel")
    parser.add_argument("--save", action="store_true", help="Record new results, refusing to overwrite")
    args = parser.parse_args()
    for key in args.tasks:
        {"bench":bench, "quality":quality, "engines":engines}[key](args)
