"""Change four independent AV1 filters at a time, reusing the decoder's setup."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

import av1_tile
import templates
import tower


def reference(raw, coeff, bits):
    # Restoration unit boundaries include AV1's 8-row vertical offset. Filtering
    # may fetch neighboring samples across a unit boundary, so crop *after* it.
    a = np.empty_like(raw)
    for k, t in enumerate(coeff):
        y = slice(0, 120) if k < 2 else slice(120, 256)
        x = slice(0, 128) if k%2 == 0 else slice(128, 256)
        a[y, x] = templates.wiener(raw, t, bits)[y, x]
    return a


def programs(seed, n):
    low = av1_tile.MINIMUM
    high = tuple(lo+size-1 for lo, size in zip(low, av1_tile.RANGES))
    zero = (0,)*6
    learned = tuple(json.loads((tower.ROOT/"models/learned.json").read_text())["taps"])
    rng = np.random.default_rng(seed)
    yield (zero,)*4
    yield (low, high, zero, av1_tile.REFERENCE)
    yield (learned, templates.FILTERS["blur"], *templates.ARITHMETIC.values())
    for _ in range(n-4):
        yield tuple(av1_tile.validate(u) for u in rng.integers(low, np.add(high, 1), (4, 6)))
    yield (zero,)*4


def verify(directory, bits, n=32):
    base = tower.ROOT/f"fixtures/identity-256-{bits}.ivf"
    raw_type, shift = ("u1", 0) if bits == 8 else ("<u2", 6)
    seed = 1757+bits
    inputs = np.random.default_rng(seed).integers(1 << bits, size=(n, 256, 256), dtype=raw_type)
    inputs[-1] = inputs[0]
    tmp = directory/f"probe-{bits}.ivf"
    binary = directory/f"tiled-{bits}.bin"
    readback = f"tiled-{bits}.y"
    expected, sizes = [], []
    copied = base.read_bytes()
    with binary.open("wb") as f:
        for x, coeff in zip(inputs, programs(seed+19, n), strict=True):
            # Verify every program with a separate decoder before submitting it.
            tmp.write_bytes(av1_tile.ivf(copied, *coeff))
            key, gold = templates.cpu(tmp, bits)
            if not np.array_equal(reference(key, coeff, bits), gold):
                raise ArithmeticError("New tile disagrees with libdav1d")
            tile = av1_tile.tile(*coeff)
            expected.append(reference(x, coeff, bits))
            sizes.append(len(tile))
            f.write(bytes([len(tile)])+tile)
            f.write((x << shift).tobytes())
    tower.put(base, binary)
    response = tower.run("./tile", "--apply", base.name, binary.name, "work/"+readback,
                         capture_output=True)
    result = json.loads(response.stdout)
    tower.fetch(readback, directory/readback)
    raw = np.fromfile(directory/readback, raw_type).reshape(inputs.shape) >> shift
    errors = int(np.count_nonzero(raw != expected))
    if errors or result["pixels"] != raw.size or not np.array_equal(inputs[0], raw[-1]):
        raise ArithmeticError(f"Incorrect AV1 reconfiguration: {errors} pixels")
    result.update(seed=seed, units_per_picture=4, min_tile_bytes=min(sizes), max_tile_bytes=max(sizes),
                  software_pixels=raw.size, software_errors=0, errors=errors, returned_to_identity=True)
    return result


def run(output):
    tower.put(tower.ROOT/"build/tile")
    with tempfile.TemporaryDirectory(dir=tower.ROOT/"build") as tmp:
        rows = [verify(Path(tmp), bits) for bits in (8, 10)]
    records = "".join(json.dumps(r)+"\n" for r in rows)
    Path(output).write_text(records)
    print(records, end="", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=tower.ROOT/"build/tile-check.jsonl")
    run(p.parse_args().out)
