"""Run with: python -m unittest discover -s tests -v. No network or CUDA imports."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import unittest
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import demo
import av1_tile
import check_tile
import digits
import hevc_templates
import reference
import templates


def records(name):
    return list(map(json.loads, (ROOT/"results"/(name+".jsonl")).read_text().splitlines()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def filter_batch(raw, taps):
    frames = np.pad(raw, ((0, 0), (2, 2), (2, 2))).reshape(8, 8, 32, 32)
    packed = frames.transpose(0, 2, 1, 3).reshape(256, 256)
    out = templates.wiener(packed, taps)
    return out.reshape(8, 32, 8, 32).transpose(0, 2, 1, 3).reshape(64, 32, 32)[:, 2:-2, 2:-2]


class Arithmetic(unittest.TestCase):
    def test_walsh_distance_and_dot(self):
        # Construct the Walsh matrix independently of the butterflies in CUDA.
        h = np.array([[1-2*((x & y).bit_count()%2) for x in range(16)] for y in range(16)], np.int32)
        np.testing.assert_array_equal(h @ h, 16*np.eye(16))
        rng = np.random.default_rng(701)
        x = rng.integers(0, 256, (33, 256), dtype=np.int32)
        w = rng.integers(-4, 5, (33, 256), dtype=np.int32)
        w[0] = -4
        w[1] = 4
        x[:2] = 255
        texture = 128+63*rng.choice([-1, 1], (33, 16, 16))
        b = texture+w.reshape(-1, 16, 16) @ h
        dots = 0
        for plane in range(8):
            sign = 2*((x >> plane) & 1)-1
            a = texture+4*sign.reshape(-1, 16, 16) @ h
            self.assertTrue(min(a.min(), b.min()) >= 0 and max(a.max(), b.max()) <= 255)
            cost = abs((a-b) @ h).sum((1, 2))//2
            np.testing.assert_array_equal(cost, 8*abs(4*sign-w).sum(1))
            dots += ((1024-cost//8+w.sum(1))//2) << plane
        np.testing.assert_array_equal(dots, (x*w).sum(1))

    def test_balanced_digits(self):
        # Largest activation/weight in the all-projections inference experiment.
        q = np.arange(-40, 41)
        h = (q+4)//9
        l = q-9*h
        self.assertEqual((int(h.min()), int(h.max()), int(l.min()), int(l.max())), (-4, 4, -4, 4))
        x = np.arange(-127, 128)[:, None]
        np.testing.assert_array_equal((x+127)*l+9*(x+127)*h-127*q, x*q)

    def test_hevc_hidden_range(self):
        z = np.arange(-3072, 3073)
        u = np.clip(z+96, 0, 255).astype(np.uint8)
        out = hevc_templates.affine(u, *hevc_templates.PROGRAMS["hidden"])
        np.testing.assert_array_equal(out, ((3*z+16)//32).clip(0, 15))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_hevc_programs(self):
        for name, params in hevc_templates.PROGRAMS.items():
            with self.subTest(program=name):
                blob = (ROOT/f"fixtures/{name}-256.hevc").read_bytes()
                a, b = hevc_templates.decode(blob)
                np.testing.assert_array_equal(b[:65536], hevc_templates.affine(a[:65536], *params))
                p = hevc_templates.fields(blob)
                d = p["luma_log2_weight_denom"][2]
                self.assertEqual((p["delta_luma_weight_l0[0]"][2]+(1<<d), d, p["luma_offset_l0[0]"][2]), params)

    def test_av1_add_and_momentum(self):
        x, y = np.indices((127, 127), dtype=np.int32)-63
        triplets = np.stack((2*x, 2*y, 2*x), axis=-1)
        a = (triplets.reshape(127, -1)+128).astype(np.uint8)
        truth = templates.wiener(a, templates.ARITHMETIC["quarter"])[:, 1::3].astype(int)-128
        np.testing.assert_array_equal(truth, x+y)
        # All 16 rounding remainders, for positive and negative velocities.
        g = np.arange(-120, 121)[:, None, None]
        v = np.arange(-127, 128)[None, :, None]
        numerator = 2*g+14*v
        rounded = (numerator+np.arange(16))//16
        np.testing.assert_array_equal(rounded.sum(-1), numerator[:, :, 0])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg with dav1d required")
    def test_real_av1_streams(self):
        filters = {**templates.FILTERS, **templates.ARITHMETIC,
                   "learned": json.loads((ROOT/"models/learned.json").read_text())["taps"]}
        for name, taps in filters.items():
            for depth in ((8, 10) if name in templates.FILTERS else (8,)):
                with self.subTest(name=name, depth=depth):
                    path = ROOT/f"fixtures/{name}-256-{depth}.ivf"
                    raw = path.read_bytes()
                    self.assertEqual(raw[:4]+raw[8:12], b"DKIFAV01")
                    first = struct.unpack_from("<I", raw, 32)[0]
                    second = struct.unpack_from("<I", raw, 44+first)[0]
                    self.assertEqual(56+first+second, len(raw))
                    base = (ROOT/f"fixtures/identity-256-{depth}.ivf").read_bytes()
                    self.assertEqual(av1_tile.ivf(base, taps), raw)
                    key, out = templates.cpu(path, depth)
                    np.testing.assert_array_equal(templates.wiener(key, taps, depth), out)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg with dav1d required")
    def test_four_wiener_kernels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"four.ivf"
            for bits in (8, 10):
                base = (ROOT/f"fixtures/identity-256-{bits}.ivf").read_bytes()
                for taps in check_tile.programs(212, 8):
                    path.write_bytes(av1_tile.ivf(base, *taps))
                    a, b = templates.cpu(path, bits)
                    np.testing.assert_array_equal(b, check_tile.reference(a, taps, bits))

    def test_wiener_ranges(self):
        for n in av1_tile.RANGES[:3]:
            for r in range(n):
                order = [av1_tile.delta(i, r, n) for i in range(n)]
                self.assertEqual(sorted(order), list(range(n)))
            codes = [av1_tile.subexp(i, n, n.bit_length()-4) for i in range(n)]
            self.assertFalse(any(a.startswith(b) for i, a in enumerate(codes) for j, b in enumerate(codes)
                                 if i != j))
        for taps in ((11, 0, 0, 0, 0, 0), (0,)*5, (0, 0, 0, -6, 8, 9), (False,)*6):
            with self.assertRaises(ValueError):
                av1_tile.tile(taps)
        self.assertRaises(ValueError, av1_tile.tile, (0,)*6, (0,)*6)


class Inference(unittest.TestCase):
    def test_examples(self):
        samples = demo.examples()
        self.assertEqual(len(samples), 40)
        self.assertEqual(len(set(r["index"] for r in samples)), 40)
        for mode in ("video", "tricodec", "learned", "robust", "mnist"):
            for row in samples[:2]:
                req = dict(action="digit", model=mode, seed=8260, noise=0, pixels=row["pixels"])
                out = reference.digit(demo.validate(req))
                self.assertEqual(list(np.argmax(out["scores"], 1)), [row["label"]]*2)
                self.assertEqual(out["backend"], "numpy")
                self.assertEqual(out["nvenc_dots"], 0)
                c, w, d = map(np.asarray, [out["costs"], out["sums"], out["dots"]])
                np.testing.assert_array_equal(1024-c//8+w, 2*d)
                self.assertEqual(out["hevc"], mode == "tricodec")
                if out["hevc"]:
                    np.testing.assert_array_equal(out["hidden"], ((3*d.sum(1)+16)//32).clip(0, 15))
                np.testing.assert_allclose(np.sum(out["scores"], 1), 1., rtol=1e-6)
        ex = reference.digit(dict(model="video", seed=8260, noise=100, pixels=samples[0]["pixels"]))
        self.assertEqual(list(np.argmax(ex["scores"], 1)), [7, 4])
        raw = reference.digit(dict(model="video", seed=8260, noise=100,
                                   taps=[0]*6, pixels=samples[0]["pixels"]))
        self.assertEqual(raw["raw"], raw["filtered"])
        self.assertEqual(raw["scores"][0], raw["scores"][1])
        self.assertEqual(len(bytes.fromhex(raw["tile"])), 18)

    def test_drawing(self):
        x = np.zeros((28, 28), np.uint8)
        np.testing.assert_array_equal(x, reference.center_drawing(x))
        x[4:20, 20:22] = 255
        y = reference.center_drawing(x)
        mass = np.column_stack(np.nonzero(y > 128)).mean(0)
        np.testing.assert_allclose(mass, [13.5, 13.5], atol=.6)

    def test_character_cache(self):
        net = reference.Text(ROOT/"models/textnet.npz")
        t = np.array([1, 2, 3, 5, 6, 9, 1, 10])
        cache = []
        outputs = np.vstack([net.forward(t[i:i+1], cache) for i in range(len(t))])
        np.testing.assert_allclose(net.forward(t), outputs, atol=2e-5)
        y = net.generate(dict(prompt="the old man opened the door, and ", length=24,
                              temperature=0, seed=1729))
        self.assertEqual(y["sample"], "then the so street that ")

    def test_reject_invalid_requests(self):
        valid = dict(action="digit", seed=0, model="video", pixels=[0]*784, noise=0)
        for kw in (dict(seed=True), dict(seed=-1), dict(noise=151), dict(model="../x"),
                   dict(pixels=[True]*784), dict(pixels=[256]*784), dict(drawing="yes"),
                   dict(taps=[1]*5), dict(taps=[1]*7), dict(taps=[0]*5+[-18]),
                   dict(taps=[True]*6), dict(taps=[.5]*6), dict(taps="bad"),
                   dict(pixels=[0]*785), dict(action="train", steps=33)):
            with self.assertRaises(ValueError):
                demo.validate({**valid, **kw})
        req = dict(action="generate", model="dense", prompt="x", length=32, seed=1, temperature=.7)
        self.assertEqual(demo.validate(req), req)
        for kw in (dict(length=97), dict(prompt="x"*97), dict(prompt=""), dict(_stream=True),
                   dict(temperature=float("nan")), dict(model="unsupported")):
            with self.assertRaises(ValueError):
                demo.validate({**req, **kw})

    @unittest.skipUnless((ROOT/"build/t10k-images-idx3-ubyte.gz").exists(), "make data for full MNIST")
    def test_official_test_file(self):
        x, gold = digits.load(test=True)
        net = digits.Digits.load(ROOT/"models/mnist.npz")
        predictions = net.forward(digits.inputs(x))[0].argmax(1)
        self.assertEqual(int((predictions == gold).sum()), 9866)
        spec = json.loads((ROOT/"models/learned.json").read_text())
        out = []
        for i in range(0, len(gold), 64):
            a = x[i:i+64]
            a = np.concatenate((a, np.repeat(a[:1], 64-len(a), axis=0)))
            values = filter_batch(a, spec["taps"])
            features = (values.reshape(64, 784)[:, digits.KEEP] >= spec["threshold"]).astype(np.float32)
            out.append(features)
        features = np.concatenate(out)[:len(gold)]
        for name, count in (("video", 9774), ("tricodec", 9795)):
            net = digits.Digits.load(ROOT/f"models/{name}.npz")
            pred = net.forward(features)[0].argmax(1)
            self.assertEqual(int((pred == gold).sum()), count)


class Evidence(unittest.TestCase):
    def test_held_out_split(self):
        books = json.loads((ROOT/"results/prose-index.json").read_text())
        self.assertEqual(len(books), 4360)
        for key in ("id", "sha256"):
            self.assertEqual(len(set(r[key] for r in books)), len(books))
        for part, n in (("train", 4352), ("val", 3), ("test", 5)):
            rows = sorted((r for r in books if r["split"] == part), key=lambda r: r["offset"])
            self.assertEqual(len(rows), n)
            offset = 0
            for r in rows:
                self.assertEqual(offset, r["offset"])
                offset += r["tokens"]
            self.assertEqual(offset, next(r["tokens"] for r in records("prose-data") if r.get("split") == part))
        with np.load(ROOT/"fixtures/lesson.npz") as f:
            self.assertEqual(f["images"].shape, (8704, 28, 28))
            self.assertTrue(np.all(f["indices"][:8192] < 55000))
            self.assertTrue(np.all(f["indices"][8192:] >= 55000))

    def test_verified_model(self):
        for name, epochs in (("video", 20), ("tricodec", 36)):
            with self.subTest(model=name):
                self.check_weights(name, epochs)

    def check_weights(self, name, epochs):
        rows = records(name+"-verify")
        for r in rows[:2]:
            self.assertEqual((r["split"], r["n"]), ("test", 10000))
            self.assertGreater(r["accuracy"], .95)
            self.assertEqual(r["applied_sha256"], sha(ROOT/f"models/{name}.npz"))
            self.assertEqual(r["sha256"], sha(ROOT/"models/robust.npz"))
            self.assertEqual(r["pixel_errors"]+r["integer_errors"]+r["logit_errors"], 0)
        self.assertEqual(sum(r["checked_pixels"] for r in rows[:2]), 15_680_000)
        train = records(name+"-train")
        self.assertEqual(train[-1]["errors"], 0)
        self.assertEqual(train[-1]["nvdec_update_values"], epochs*214*199168)
        if name == "tricodec":
            self.assertEqual(sum(r["checked_hevc"] for r in rows[:2]), 5_120_000)
            self.assertEqual(train[-1]["checked_hevc_values"], train[-1]["nvdec_hidden_values"])
            self.assertEqual(train[-1]["checked_hevc_values"], 600_571_904)
        best = [r for r in train[1:] if r["saved"]][-1]
        self.assertEqual(best["clean"], records(name+"-validation")[0]["accuracy"])
        self.assertEqual(best["noisy"], records(name+"-validation")[1]["accuracy"])

    def test_hardware_controls(self):
        self.assertEqual(sum(r["bytes"] for r in records("hevc-direct")), 393216)
        self.assertTrue(all(r["different"] == 0 for r in records("hevc-direct")))
        self.assertTrue(all(r["errors"]+r["software_decode_errors"] == 0 for r in records("filters")))
        self.assertEqual(sum(r["checked"] for r in records("filters")), 7864320)
        self.assertEqual(sum(r["outputs"] for r in records("toy")[:6] if not r["errors"]), 196608)
        self.assertGreater(records("toy")[6]["errors"], 0)
        self.assertFalse(any(r.get("unflagged_errors", 0) for r in records("toy")))
        trace = records("lesson")[0]["trace"]
        v = (trace["left"]+14*trace["velocity_before"]+trace["right"]+8)//16
        self.assertEqual(v, trace["velocity"])
        self.assertEqual(trace["master"], np.clip(trace["master_before"]+trace["step"], -56, 56))


if __name__ == "__main__":
    unittest.main()
