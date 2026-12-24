"""Translate the supervised Wiener parameters into standard AV1 syntax."""
import argparse
import json
from pathlib import Path

import numpy as np
import templates


def export(enc, spec, path):
    taps = json.loads(Path(spec).read_text())["taps"]
    if len(taps) != 6 or not all(type(t) is int for t in taps):
        raise ValueError("Expected six integer taps")
    templates.write_template(enc, path, 256, taps)
    key, inter = templates.cpu(path, 8)
    if not np.array_equal(inter, templates.wiener(key, taps)):
        raise ArithmeticError("Exported AV1 stream differs from the trained filter")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--enc", default="build/aom-build/aomenc")
    p.add_argument("--spec", type=Path, default=Path("models/learned.json"))
    p.add_argument("--out", type=Path, default=Path("fixtures/learned-256-8.ivf"))
    a = p.parse_args()
    export(a.enc, a.spec, a.out)
