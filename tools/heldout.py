"""Reproduce the five-book evaluation from a staged corpus and the demo catalog."""
import argparse
import json
import math

import run_suite
import story_models
import tower


def check(name, meta, scores, ablations):
    """Compare independently computed base-model losses and verify book coverage."""
    n = 455833 if name == "novel" else 459673
    ids = {"10007", "10082", "113", "4517", "105"}
    memory = meta["memory"]
    if scores[0]["sha256"] != meta["sha256"] or scores[-1]["memory"] != memory["sha256"]:
        raise ArithmeticError("Wrong model or memory")
    if ablations[0]["sha256"] != meta["sha256"]:
        raise ArithmeticError("Wrong ablation weights")
    for records, field in ((scores, "book"), (ablations, "id")):
        summary, = [r for r in records if r.get("summary")]
        if summary["targets"] != n or not summary["strict"] or summary["split"] != "test" or \
                summary["excluded"] != 459673-n or summary["books"] != 5:
            raise ArithmeticError("Unexpected test population")
        if {r[field] for r in records if field in r} != ids:
            raise ArithmeticError("Unexpected test books")
        if any(r.get("errors") or r.get("feature_errors") for r in records):
            raise ArithmeticError("Hardware comparison failed")
    for record in scores[1:]:
        row, = [r for r in ablations if r.get("id") == record.get("book")
                and (r.get("summary") or "id" in r)]
        if row["targets"] != record["targets"] or not math.isclose(
                record["base"], row["nll"], rel_tol=0., abs_tol=2e-5):
            raise ArithmeticError("The two base-model evaluations disagree")
    r = scores[-1]
    if not r["video"]["checked_matrix_outputs"] or not r["base_stats"]["checked_matrix_outputs"] \
            or not r["max_nll_error"] < 5e-5:
        raise ArithmeticError("Missing hardware verification")
    return r


def score(name, meta, *, save=False):
    data = "work/prose" if name == "novel" else "work/shelf"
    args = ["--model", name+".npz", "--data", data, "--split", "test", "--strict"]
    scores = run_suite.run(name+"-heldout", "train_chapter.py", "score", *args,
                           "--memory", meta["memory"]["file"], "--length", "1024", save=save)
    ablations = run_suite.run(name+"-test", "prose_eval.py", "score", *args,
                              "--batch", "8" if name == "novel" else "4", "--verify", save=save)
    return check(name, meta, scores, ablations)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("novel", "folio", "all"), default="all")
    p.add_argument("--save", action="store_true", help="Save new evidence, refusing to overwrite")
    a = p.parse_args()
    root = tower.ROOT
    catalog = json.loads((root/"models/stories.json").read_text())
    story_models.files(root/"models")
    for name, meta in catalog["models"].items():
        if a.model in ("all", name):
            r = score(name, meta, save=a.save)
            print(name, {k:r[k] for k in ("targets", "excluded", "base_perplexity", "perplexity",
                                         "base_top1", "top1", "errors")}, flush=True)
