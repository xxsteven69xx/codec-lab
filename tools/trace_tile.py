"""Recover the fixed AV1 tile decision sequence using a local libaom test build."""
import os
from pathlib import Path
import shlex
import subprocess

from templates import write_template


def main():
    root = Path(__file__).resolve().parents[1]
    build = root/"build/aom-build"
    trace = build/"symbols.txt"
    cmd = subprocess.check_output(["ninja", "-t", "commands", "aomenc"], cwd=build, text=True)
    # Collect the same objects as the aomenc target without touching its executable.
    objects = [w for w in shlex.split(cmd.splitlines()[-1]) if w.endswith(".o")]
    if "CMakeFiles/aomenc.dir/apps/aomenc.c.o" not in objects:
        raise ValueError("Unexpected libaom link recipe")
    hooks = ["od_ec_encode_bool_q15", "od_ec_encode_cdf_q15", "od_ec_enc_init", "od_ec_enc_done"]
    subprocess.run(["cc", "-O2", "-c", root/"src/trace.c", "-o", "trace.o"], cwd=build, check=True)
    subprocess.run(["c++", "trace.o", *objects, *("-Wl,--wrap="+fn for fn in hooks),
                    "libaom.a", "-lm", "-o", "trace-encoder"], cwd=build, check=True)
    os.environ["CODEC_LAB_TRACE"] = str(trace)
    write_template(build/"trace-encoder", build/"trace.ivf", 256, (0,)*6)
    print(trace.read_text())


if __name__ == "__main__":
    main()
