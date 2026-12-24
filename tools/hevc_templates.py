"""Build tiny weighted-prediction programs using the HEVC P-slice header.

FFmpeg locates the fields in our own synthetic x265 stream. We change only
the signalled luma weight, offset and byte alignment. The CABAC body and the
reference picture remain intact. Every exported stream is software-decoded
and checked before any device sees it.
"""
import argparse
from pathlib import Path
import re
import subprocess

import numpy as np

W = 256
Y = W*W
N = Y*3//2
PROGRAMS = {
    "affine": (3, 2, 16),
    "relu": (4, 2, -106),
    "double": (8, 2, 0),
    "reverse": (-4, 2, 127),
    # Pack a signed dot z as sat_u8(z+96). Then this maps it to
    # clamp(floor((3*z+16)/32), 0, 15), including both saturation tails.
    "hidden": (3, 5, -9),
}


def affine(x, w, d, a):
    return (((x.astype(np.int32)*w+((1<<d)//2)) >> d)+a).clip(0, 255).astype(np.uint8)


def encode(raw):
    options = ("pools=1:log-level=error:ref=1:bframes=0:keyint=32:min-keyint=32:no-sao=1:"
               "weightp=1:ctu=32:frame-threads=1:qp=20:scenecut=0:cutree=0:aq-mode=0:rc-lookahead=0")
    return subprocess.check_output(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
        "-s", "256x256", "-r", "10", "-i", "-", "-c:v", "libx265", "-x265-params", options,
        "-f", "hevc", "-"], input=raw)


def decode(stream):
    buf = subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-f", "hevc", "-i", "-",
                                  "-pix_fmt", "nv12", "-f", "rawvideo", "-"], input=stream)
    return np.frombuffer(buf, np.uint8).reshape(2, N)


def fields(stream):
    p = subprocess.run(["ffmpeg", "-v", "info", "-f", "hevc", "-i", "-", "-c:v", "copy",
                        "-bsf:v", "trace_headers", "-f", "null", "-"], input=stream,
                       check=True, capture_output=True)
    out = {}
    for m in re.finditer(r"\]\s+(\d+)\s+([\w\[\]]+)\s+([01]+) = (-?\d+)", p.stderr.decode()):
        offset, name, code, value = m.groups()
        out[name] = (int(offset), len(code), int(value))
    return out


def se(n):
    bits = bin(-2*n+1 if n <= 0 else 2*n)[2:]
    return "0"*(len(bits)-1)+bits


def ue(n):
    bits = bin(n+1)[2:]
    return "0"*(len(bits)-1)+bits


def escape(raw):
    out = bytearray()
    for x in raw:
        if x <= 3 and out[-2:] == b"\0\0":
            out.append(3)
        out.append(x)
    return bytes(out)


def remap(stream, w, d, a):
    f = fields(stream)
    if f["luma_weight_l0_flag[0]"][2] != 1 or f["chroma_weight_l0_flag[0]"][2] != 0:
        raise ValueError("Unexpected x265 prediction table")
    denom, _, _ = f["luma_log2_weight_denom"]
    chroma, size_chroma, _ = f["delta_chroma_log2_weight_denom"]
    # The final NAL contains exactly one TRAIL_R slice. Trace offsets include
    # the 16-bit NAL header, and are expressed in unescaped RBSP coordinates.
    pos = stream.rindex(b"\0\0\1")+3
    if (stream[pos] >> 1) & 63 != 1:
        raise ValueError("Unexpected final NAL")
    nal = re.sub(b"\0\0\x03(?=[\x00-\x03])", b"\0\0", stream[pos:])
    bits = "".join(format(x, "08b") for x in nal)
    start, size, _ = f["delta_luma_weight_l0[0]"]
    right, n, _ = f["luma_offset_l0[0]"]
    align = f["alignment_bit_equal_to_one"][0]
    if not (start+size == right and right+n <= align < len(bits)):
        raise ValueError("Inconsistent slice header offsets")
    header = (bits[:denom]+ue(d)+se(0)+bits[chroma+size_chroma:start]+
              se(w-(1<<d))+se(a)+bits[right+n:align]+"1")
    header += "0"*(-len(header)%8)
    changed = int(header, 2).to_bytes(len(header)//8, "big")+nal[(align+8)//8:]
    return stream[:pos]+escape(changed)


def write(out):
    out.mkdir(parents=True, exist_ok=True)
    y = np.random.default_rng(999).integers(135, 235, (W, W), dtype=np.uint8)
    neutral = b"\x80"*(Y//2)
    frame = y.tobytes()+neutral
    key = decode(encode(frame+frame))[0, :Y]
    target = affine(key, *PROGRAMS["affine"])
    base = encode(frame+target.tobytes()+neutral)
    for name, params in PROGRAMS.items():
        stream = remap(base, *params)
        first, second = decode(stream)
        np.testing.assert_array_equal(first[:Y], key)
        np.testing.assert_array_equal(second[:Y], affine(key, *params))
        np.testing.assert_array_equal(second[Y:], first[Y:])
        parsed = fields(stream)
        d = parsed["luma_log2_weight_denom"][2]
        assert (parsed["delta_luma_weight_l0[0]"][2]+(1<<d), d, parsed["luma_offset_l0[0]"][2]) == params
        print(name, params, "bytes", len(stream), "last NAL", len(stream)-stream.rindex(b"\0\0\1")-3)
        (out/f"{name}-256.hevc").write_bytes(stream)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("fixtures"))
    write(p.parse_args().out)
