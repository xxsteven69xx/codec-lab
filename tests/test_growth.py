"""Shape and optimizer lineage checks run without PyTorch or a GPU."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from growth import compatible, itinerary, parameter, readins, topology


def shape(depth, banks, width=768):
    return SimpleNamespace(width=width, inner=2048, depth=depth, banks=banks,
                           window=512, channels=64)


class Growth(unittest.TestCase):
    def test_originals_kept_once(self):
        for n in range(1, 37):
            for m in range(n, 37):
                plan = itinerary(n, m)
                self.assertEqual([i for i, orig in plan if orig], list(range(n)))
                self.assertEqual([i for i, _ in plan], sorted(i for i, _ in plan))
                self.assertEqual(len(plan), m)
                self.assertEqual(plan[0], (0, True))

    def test_transfer(self):
        for parent, child in [(shape(12, 1), shape(24, 2)), (shape(24, 2), shape(36, 3))]:
            plan = topology(parent, child)
            for i, (src, orig) in enumerate(plan):
                for name in ("first", "second", "out", "qkv", "gate", "down"):
                    source, carried = parameter(f"blocks.{i}.{name}.weight", plan, parent.banks)
                    self.assertEqual(carried, orig)
                    if name in ("out", "down") and not orig:
                        self.assertIsNone(source)
                    else:
                        self.assertEqual(source, f"blocks.{src}.{name}.weight")
            for name in ("embed.weight", "codec.weight", "norm.weight"):
                self.assertEqual(parameter(name, plan, parent.banks), (name, True))
            for k in range(child.banks-1):
                name = f"bridges.{k}.weight"
                expected = (name, True) if k < parent.banks-1 else (None, False)
                self.assertEqual(parameter(name, plan, parent.banks), expected)
            incoming = readins(parent.depth, parent.banks)
            outgoing = readins(child.depth, child.banks)
            self.assertEqual(tuple(plan[i][0] for i in outgoing[:len(incoming)]), incoming)
            self.assertEqual(len(set(outgoing)), len(outgoing))

    def test_guard(self):
        source = shape(24, 2)
        for dest in (shape(24, 1), shape(24, 2, 512), shape(12, 2)):
            with self.assertRaises(ValueError):
                topology(source, dest)
        with self.assertRaises(ValueError):
            topology(shape(3, 2), shape(6, 2))
        recipe = dict(seed=82, batch=8, corpus="abc", tokenizer="def", micro=2)
        compatible(recipe, dict(recipe, micro=1))
        for key in ("seed", "batch", "corpus", "tokenizer"):
            with self.assertRaises(ValueError):
                compatible(recipe, {**recipe, key:None})
