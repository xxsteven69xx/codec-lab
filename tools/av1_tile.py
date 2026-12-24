"""Write AV1 Wiener restoration instructions for Codec Lab's fixed 256² picture.

The key frame supplies the sequence header and initial reference. The second
picture uses a single tile of 16 skipped, zero-motion 64² blocks. Four 128²
restoration units can each carry a different six-tap program. No RD search,
video encoder executable, or changes to an AV1 decoder are required.

The symbol sequence and initial CDF intervals for this particular picture can
be reproduced with tools/trace_tile.py. See AV1 §§5.11.57, 7.17, 8.2 and the
libaom references in THIRD_PARTY.md. This is not a general AV1 encoder.
"""
import argparse
from operator import index
from pathlib import Path
import struct


# Model-facing order is horizontal followed by vertical. The wire order is V,H.
REFERENCE = (3, -7, 15)*2
MINIMUM = (-5, -23, -17)*2
RANGES = (16, 32, 64)*2
UNIT_AT = (0, 2, 8, 10)
# Partition, skip, mode and reference choices. Positive entries encode the
# first symbol, negative entries the second symbol in a binary alphabet.
MODES = {
    "a": (-1097, -31962, 15795, 13121, 7995, -8733, -30593, 8794),
    "b": (-16253, -31962, 3024, 1574, 873, -24382, -30593, 4146),
    "c": (-28192, -31962, 3024, 1574, 873, -28092, -30593, 12845),
}
ORDER = "abbbbcccbcccbccc"
FRAME_HEADER = bytes.fromhex("34 03 80 80 00 00 46 1c 00 00 02 82 20 00")


def validate(taps):
    if len(taps) != 6:
        raise ValueError("Provide six AV1 taps: h0 h1 h2 v0 v1 v2")
    out = []
    for v, lo, n in zip(taps, MINIMUM, RANGES, strict=True):
        if isinstance(v, bool) or not lo <= index(v) < lo+n:
            raise ValueError(f"AV1 tap {v} outside [{lo}, {lo+n-1}]")
        out.append(index(v))
    return tuple(out)


def delta(value, ref, size):
    """Finite nonnegative recentering, including the asymmetric tail."""
    if 2*ref > size:
        value, ref = size-1-value, size-1-ref
    if value > 2*ref:
        return value
    return 2*abs(value-ref)-(value < ref)


def subexp(x, size, k):
    """Return the literal bits of one AV1 finite subexponential code."""
    prefix, width = "", k
    while size > 3*(1 << width):
        group = 1 << width
        if x < group:
            return prefix+"0"+format(x, f"0{width}b")
        prefix += "1"
        x -= group
        size -= group
        width = k+len(prefix)-1
    # Truncated binary code for the final group.
    width = (size-1).bit_length()
    short = (1 << width)-size
    return prefix+(format(x, f"0{width-1}b") if x < short else format(x+short, f"0{width}b"))


class Range:
    """AV1 Q15 intervals. One Python integer holds the entire short bit string."""
    def __init__(self):
        self.lo = self.used = 0
        self.span = 32768

    def emit(self, p, others=1):
        cut = ((self.span >> 8)*(abs(p) >> 6) >> 1)+4*others
        if p < 0:
            self.lo += self.span-cut
            self.span = cut
        else:
            self.span -= cut
        shift = 16-self.span.bit_length()
        self.span <<= shift
        self.lo <<= shift
        self.used += shift

    def finish(self):
        # Terminate within the final interval with a 1, then byte-align.
        suffix = ((self.lo+16383) >> 14) | 1
        nbits = self.used+1
        return (suffix << (-nbits % 8)).to_bytes((nbits+7)//8, "big")


def tile(*kernels):
    """One shared six-tap kernel or four in raster order: TL, TR, BL, BR."""
    if len(kernels) not in (1, 4):
        raise ValueError("One or four Wiener kernels required")
    units = iter([validate(t) for t in kernels]*(4//len(kernels)))
    ref = REFERENCE
    writer = Range()
    for i, mode in enumerate(ORDER):
        if i in UNIT_AT:
            writer.emit(-21198)  # use_wiener=1
            values = next(units)
            for j in (3, 4, 5, 0, 1, 2):
                base, n = MINIMUM[j], RANGES[j]
                code = delta(values[j]-base, ref[j]-base, n)
                for b in subexp(code, n, j%3+1):
                    writer.emit(-16384 if b == "1" else 16384)
            ref = values
        writer.emit(12631, 9)
        for p in MODES[mode]:
            writer.emit(p)
        if mode != "a":
            writer.emit(3252, 2)
    return writer.finish()


def picture(*kernels):
    data = FRAME_HEADER+tile(*kernels)
    if len(data) >= 128:
        raise ValueError("Unexpected AV1 payload size")
    return b"\x12\x00\x32"+bytes([len(data)])+data


def ivf(base, *kernels):
    """Use the matching 8/10-bit identity fixture as a source of the key frame."""
    if base[:4] != b"DKIF" or base[8:16] != b"AV01\x00\x01\x00\x01":
        raise ValueError("Expected a 256×256 AV1 IVF fixture")
    end = 44+struct.unpack_from("<I", base, 32)[0]
    if base[end+12:] != picture((0,)*6):
        raise ValueError("Expected the identity template with its original zero-motion picture")
    payload = picture(*kernels)
    return base[:end]+struct.pack("<IQ", len(payload), 1)+payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--taps", type=int, nargs=6, action="append", required=True,
                   help="h0 h1 h2 v0 v1 v2; repeat four times for different restoration units")
    p.add_argument("--bits", type=int, choices=(8, 10), default=8)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    base = Path(__file__).resolve().parents[1]/f"fixtures/identity-256-{a.bits}.ivf"
    a.out.write_bytes(ivf(base.read_bytes(), *a.taps))
    print(f"{a.out}: {len(picture(*a.taps))} byte inter picture, tile={tile(*a.taps).hex()}")
