"""CPU coverage for the split audit, performance comparisons and worker framing."""
from pathlib import Path
import hashlib
import json
import random
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import climb
import demo
import heldout
import story_models
from book_windows import chunks
from overlap_text import merge
from shelf import Overlap


class Story(unittest.TestCase):
    def test_final_book_scores(self):
        catalog = demo.library()
        evidence = demo.evidence()
        self.assertEqual(set(catalog["models"]), {"novel", "folio"})
        for name, meta in catalog["models"].items():
            with self.subTest(name=name):
                scored = evidence[name+"-heldout"]
                direct = evidence[name+"-test"]
                result = heldout.check(name, meta, scored, direct)
                for key in ("correct", "base_correct", "targets", "excluded"):
                    self.assertEqual(sum(r[key] for r in scored if "book" in r), result[key])
                self.assertLess(result["perplexity"], result["base_perplexity"])
                self.assertGreater(result["correct"], result["base_correct"])
                self.assertTrue(all(r["delta"] < 0 for r in scored if "book" in r))
                self.assertTrue(all(r["nll"] < r["no_stem_nll"] for r in direct if "id" in r))
                self.assertEqual(result["window"], meta["window"])
                self.assertEqual(result["capacity"], meta["memory"]["capacity"])
                with self.assertRaises(ArithmeticError):
                    heldout.check(name, meta, scored[:1]+scored[2:], direct)

    def test_published_folio(self):
        meta = demo.library()["models"]["folio"]
        self.assertEqual((meta["parameters"], meta["projections"]), (91_310_848, 50))
        self.assertEqual((meta["tokens"], meta["step"]), (196_608_000, 12_000))
        runs = list(map(json.loads, (ROOT/"results/folio-train.jsonl").read_text().splitlines()))
        final = next(r for r in runs if r["stage"] == "progress" and r["step"] == meta["step"])
        self.assertEqual(final["tokens"], meta["tokens"])
        self.assertEqual(final["errors"], 0)
        self.assertGreater(final["nvenc_backward_dots"], 0)
        self.assertGreater(final["nvdec_update_values"], 0)
        with np.load(ROOT/"models/folio.npz", allow_pickle=False) as m:
            self.assertEqual(float(m["validation"]), final["best"])
            self.assertEqual(m["stem"].shape, (64, 256))

    def test_overlap_boundaries(self):
        self.assertEqual(chunks(600, 256), [(0, 600)])
        self.assertEqual(chunks(600, 256, [(0, 255)]), [(256, 344)])
        self.assertEqual(chunks(600, 256, [(255, 256)]), [(512, 88)])
        self.assertEqual(chunks(600, 256, [(256, 257)]), [(0, 256), (512, 88)])
        self.assertEqual(chunks(600, 256, [(256, 257), (512, 600)]), [(0, 256)])
        self.assertEqual(chunks(600, 256, [(0, 600)]), [])
        index = json.loads((ROOT/"results/prose-index.json").read_text())
        intervals = json.loads((ROOT/"results/prose-overlap.json").read_text())["intervals"]
        spans = [chunks(r["tokens"]-2, 256, intervals[r["id"]]) for r in index if r["split"] == "test"]
        self.assertEqual(sum(n for parts in spans for _, n in parts), 455833)
    def test_catalog(self):
        catalog = demo.library()
        archives = story_models.files(ROOT/"models")
        self.assertIn(catalog["default"], catalog["models"])
        for name, entry in catalog["models"].items():
            with self.subTest(name=name):
                meta = story_models.inspect(ROOT/"models", name)
                self.assertEqual(meta, {**entry, "memory":None})
                self.assertIn(ROOT/"models"/(name+".npz"), archives)
                if mem := entry["memory"]:
                    label = Path(mem["file"]).stem
                    self.assertEqual(mem, story_models.verify_memory(ROOT, meta, label))
                    self.assertIn(ROOT/"models"/mem["file"], archives)
                    self.assertLess(mem["validation_ppl"], mem["base_ppl"])

    def test_conditional_memory(self):
        prefix = ROOT/"results/conditional-2048"
        def records(name):
            return list(map(json.loads, Path(str(prefix)+name+".jsonl").read_text().splitlines()))
        archive = ROOT/"models/conditional-2048.npz"
        with np.load(archive, allow_pickle=False) as m:
            self.assertEqual(str(m["arch"]), "chapter2")
            self.assertEqual(int(m["capacity"]), 2048)
            self.assertEqual(m["weight"].shape, (128, 256))
            self.assertEqual(m["scalar"].shape, (11,))
            self.assertAlmostEqual(float(np.exp(-m["rarity"]).sum()), 1., places=6)
        checks = records("-checks")
        self.assertEqual([r["width"] for r in checks if r["test"] == "memory_training"], [512,768])
        causal = [r for r in checks if r["test"] == "causality"]
        self.assertEqual(len(causal), 3)
        for r in causal:
            self.assertTrue(r["conditional"])
            self.assertEqual(r["past_loss_mismatches"], 0)
            for kind in ("streaming", "prefill", "subsample", "chunk"):
                self.assertLess(r[kind+"_error"], 3.e-5)
        video = records("-hardware")
        self.assertTrue(all(d["delta"]<0 for d in video[1:]))
        self.assertEqual(video[-1]["video"]["checked_matrix_outputs"], 33_062_912)
        self.assertEqual(video[-1]["video"]["checked_hevc_values"], 16_531_456)
        self.assertEqual(video[-1]["video"]["checked_av1_values"], 33_062_912)
        self.assertEqual(video[-1]["base_stats"]["checked_matrix_outputs"], 4_132_864)
        self.assertEqual(sum(r.get("correct", 0) for r in records("-probes")
                             if r.get("intervening_tokens") == 896), 25)
        self.assertEqual(records("-dense")[-2]["checked_tokens"], 6)

    def test_story_limits(self):
        req = dict(action="generate", model="story", seed=0, prompt="A"*12000,
                   length=768, memory=True, temperature=.7)
        self.assertEqual(demo.validate(req), req)
        for changes in (dict(memory=False), dict(memory=1), dict(memory="yes"), dict(model="text"),
                        dict(avoid_repeat=1), dict(avoid_repeat="no"),
                        dict(model="dense"), dict(model="atlas-dense"), dict(length=769),
                        dict(prompt="A"*12001), dict(model=["story"])):
            with self.assertRaises(ValueError):
                demo.validate({**req, **changes})

    def test_sampling_replay(self):
        def runs(suffix):
            path = ROOT/"results"/("conditional-2048-sampling"+suffix+".jsonl")
            return list(map(json.loads, path.read_text().splitlines()))
        cuda, video = runs(""), runs("-video")
        gold = {(r["seed"], r["phrase"]):r["sample"] for r in cuda if "sample" in r}
        actual = [r for r in video if "sample" in r]
        self.assertEqual(len(actual), 48)
        for r in actual:
            self.assertEqual(r["sample"], gold[(r["seed"], r["phrase"])])
        a, b = [r for r in video if r.get("summary")]
        self.assertEqual((a["phrase"],b["phrase"]), (0,1.5))
        self.assertLess(b["repeat_4"], .7*a["repeat_4"])
        self.assertLess(b["word_3"], a["word_3"])
        self.assertLess(b["nll"], a["nll"]+.15)
        self.assertEqual(video[-1]["counters"]["hevc_frames"], 9216)

    def test_graph_replay(self):
        runs = list(map(json.loads, (ROOT/"results/graph-checks.jsonl").read_text().splitlines()))
        self.assertEqual(runs[-1]["replayed_microbatches"], 90)
        for banks in (1, 2, 3):
            rows = [r for r in runs if r["banks"] == banks]
            self.assertEqual([(r["graph"], r["hardware"]) for r in rows],
                             [(False,False),(True,False),(True,True)])
            self.assertEqual(len({r["sha256"] for r in rows}), 1)
            self.assertTrue(all(r["rng"] and r["optimizer"] and r["gradients"] for r in rows))
            self.assertTrue(all(r["steps"] == 8 and r["errors"] == 0 for r in rows))
            for name in ("checked_matrix_outputs", "checked_av1_values", "checked_hevc_values",
                         "nvdec_update_values"):
                self.assertGreater(rows[-1]["counters"][name], 0)

    def test_balanced_probes(self):
        for filename, count in (("roles",48),("recall",36)):
            results = list(map(json.loads, (ROOT/f"results/disjoint-{filename}.jsonl").read_text().splitlines()))
            self.assertEqual(results[0]["books"], ["10029","2641","289"])
            for r in results:
                if r.get("summary"):
                    self.assertEqual(r["choices"], count*(6 if r["intervening_tokens"] else 1))
                    self.assertEqual(r["pairs"]*2, r["choices"])
                    self.assertLessEqual(2*r["both"], r["correct"])
                    self.assertEqual(sum(v["correct"] for v in r["groups"].values()), r["correct"])
                if "results" in r:
                    self.assertNotIn("text", r)
                    self.assertNotIn("prompt", r)
                    self.assertEqual(r["results"]["base"]["choices"], r["results"]["disjoint-2048"]["choices"])

    def test_all_start_alignments(self):
        raw = random.Random(1206).randbytes(8192)
        held = Overlap([raw])
        for start in range(31):
            for pre in range(16):
                text = bytes(2*pre)+raw[2*start:2*start+94]+bytes(100)
                self.assertTrue(held.matches(text))
        self.assertEqual(held.matches(bytes(2048)), 0)
        self.assertEqual(merge([(5, 10), (32, 51), (9, 20), (31, 40)]), [[5, 20], [31, 51]])

    def test_shelf(self):
        p = ROOT/"results/shelf-index.json"
        rows = json.loads(p.read_bytes())
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        earlier = json.loads((ROOT/"results/prose-index.json").read_bytes())
        self.assertEqual([r for r in earlier if r["split"] != "train"],
                         [r for r in rows if r["split"] != "train"])
        archive = list(map(json.loads, (ROOT/"results/shelf-data.jsonl").read_text().splitlines()))
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), archive[-1]["index"])
        train = [r for r in rows if r["split"] == "train"]
        self.assertEqual(sum(r["tokens"] for r in train), 1437303332)
        self.assertEqual(len(set(r["id"] for r in train)), 13646)
        for s in range(6):
            group = [r for r in train if r["shard"] == s]
            self.assertEqual(group[0]["offset"], 0)
            for a, b in zip(group, group[1:]):
                self.assertEqual(a["offset"]+a["tokens"], b["offset"])
        overlaps = json.loads((ROOT/"results/shelf-overlap.json").read_bytes())
        self.assertEqual(overlaps["minimum"], 32)
        self.assertFalse(overlaps["train_ids"])
        self.assertFalse(any(overlaps["intervals"].values()))
        self.assertEqual(len(overlaps["intervals"]), 8)

    def test_brackets(self):
        def variant(groups, speed, other=10):
            return dict(config=dict(sha256="one", groups=groups), medians=dict(decode=speed, prefill=other),
                        rows=[dict(ids=[1, 5, i], decode=speed, prefill=other) for i in range(7)])
        a, b = variant(1, 5.), variant(4, 8.)
        self.assertEqual(climb.compare(a, b, a)["verdict"], "keep")
        self.assertEqual(climb.compare(b, a, b)["verdict"], "reject")
        self.assertEqual(climb.compare(a, variant(4, 8, 9), a)["verdict"], "reject")
        b["rows"][0]["ids"].append(42)
        with self.assertRaises(ArithmeticError):
            climb.compare(a, b, a)

    def test_stream_transport(self):
        # Use an ordinary line-based child to exercise the local pipe framing.
        # Several events in one write must not get stuck in a buffered reader.
        code = """import sys,json
for line in sys.stdin:
    request = json.loads(line)
    if request["_stream"]:
        sys.stdout.write('{"event":"partial","text":" A"}\\n{"event":"partial","text":" B"}\\n')
    print('{"sample":" A B"}',flush=True)
"""
        req = dict(action="generate", model="folio", length=2, seed=12, temperature=1., prompt="Hello")
        with patch("tower.container_command", return_value=[sys.executable, "-u", "-c", code]):
            worker = demo.Remote()
            try:
                partial = []
                final = worker(demo.validate(req), partial.append)
                self.assertEqual("".join(r["text"] for r in partial), final["sample"])
                self.assertEqual(worker(req), final)
            finally:
                worker.close()
