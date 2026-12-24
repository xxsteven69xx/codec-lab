"""Prepare both language datasets in a private Tower workspace and verify the manifests."""
import argparse
import hashlib
import json
from pathlib import Path

import tower


ROOT = tower.ROOT


def verify(path, expected):
    gold = ROOT/expected
    if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(gold.read_bytes()).digest():
        raise ArithmeticError(f"{path.name}: copy differs from {gold}; inspect the corpus and tokenizer versions")


def data(shelf, dest):
    name = "shelf" if shelf else "prose"
    with (dest/(name+"-data.jsonl")).open("wb") as stream:
        tower.run("python3", "-u", name+".py", "extract", timeout=3600, stdout=stream)
        tower.container("python3", "-u", name+".py", "encode", timeout=5400, stdout=stream)
    manifest = dest/(name+"-index.json")
    tower.fetch(manifest.name, manifest)
    verify(manifest, "results/"+manifest.name)
    record = dest/(name+"-data.jsonl")
    rows = list(map(json.loads, record.read_text().splitlines()))
    gold = list(map(json.loads, (ROOT/"results"/record.name).read_text().splitlines()))
    def hashes(trial):
        return [r["sha256"] for r in trial if "sha256" in r]
    if hashes(rows) != hashes(gold):
        raise ArithmeticError("A training shard or evaluation split changed")
    if not shelf:
        tower.fetch("prose.model", dest/"prose.model")
        verify(dest/"prose.model", "models/prose.model")
    with (dest/(name+"-overlap.jsonl")).open("wb") as stream:
        tower.run("python3", "-u", "overlap_text.py", "--data", "work/"+name, timeout=2400, stdout=stream)
    overlap = dest/(name+"-overlap.json")
    tower.fetch("shelf-overlap.json" if shelf else "overlap.json", overlap)
    verify(overlap, "results/"+overlap.name)
    print(name, "verified", len(hashes(rows)), "binary streams and the held-out overlap audit", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", choices=("prose", "shelf", "all"), default="all")
    p.add_argument("--replace", action="store_true", help="Rebuild an existing staged dataset")
    a = p.parse_args()
    dest = ROOT/"build"/"prepared"
    dest.mkdir(parents=True, exist_ok=True)
    parts = ["prose", "shelf"] if a.part == "all" else [a.part]
    for name in parts:
        present = tower.run("python3", "-c", f"import os;print(int(os.path.exists('work/{name}/index.json')))",
                            capture_output=True, text=True)
        if present.stdout.strip() != "0" and not a.replace:
            raise FileExistsError(f"work/{name} is populated. Use a fresh staging area or --replace.")
    tower.put(*(ROOT/"tools"/(name+".py") for name in ("prose", "shelf", "overlap_text")))
    for name in parts:
        data(name == "shelf", dest)
