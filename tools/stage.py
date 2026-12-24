"""Build and stage a self-contained demo or experiment without installing on Tower."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

import tower

ROOT = tower.ROOT
BUILD = ROOT/"build"
DEMO = ["codec", "digits", "gpu_digits", "resident", "worker", "language", "corpus", "av1_tile",
        "learned", "lesson", "train_video_digits", "video_train", "video_linear", "novel", "prose_eval",
        "folio", "folio_video", "growth", "chapter", "story_models", "book_windows"]
NP_WHEEL = (
    "https://files.pythonhosted.org/packages/65/fb/2b23769462b34398d9326081fad5655198fcf18966fcb1f1e49db44fbf31/"
    "numpy-2.3.5-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
    "8cba086a43d54ca804ce711b2a940b16e452807acebe7852ff327f1ecd49b0d4")
JIT_WHEEL = (
    "https://files.pythonhosted.org/packages/46/0c/c75bbfb967457a0b7670b8ad267bfc4fffdf341c074e0a80db06c24ccfd4/"
    "nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
    "e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9")


def download(url, sha):
    BUILD.mkdir(exist_ok=True)
    dest = BUILD/url.rsplit("/", 1)[-1]
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
        return dest
    with urllib.request.urlopen(url, timeout=90) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise IOError("Unexpected checksum for "+url)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def data():
    from digits import HASHES
    def fetch(pair):
        name, sha = pair
        try:
            return download("https://storage.googleapis.com/cvdf-datasets/mnist/"+name, sha)
        except OSError:
            return download("https://ossci-datasets.s3.amazonaws.com/mnist/"+name, sha)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(fetch, HASHES.items()))


def samples():
    import numpy as np
    from digits import load
    data()
    images, labels = load(test=True)
    selection = np.r_[19, 0:19, 20:40].astype(np.int32)
    np.savez_compressed(ROOT/"fixtures"/"sample-digits.npz", images=images[selection],
                        labels=labels[selection], indices=selection)
    # Only the training file enters the lesson. The last 512 are disjoint
    # validation examples. None of the official 10,000 test images are used.
    images, labels = load(test=False)
    selection = np.r_[0:8192, 55000:55512].astype(np.int32)
    np.savez_compressed(ROOT/"fixtures"/"lesson.npz", images=images[selection],
                        labels=labels[selection], indices=selection)


def native():
    subprocess.run(["make", "-j4", "all"], cwd=ROOT, check=True, stdout=sys.stderr)
    src, ptx = ROOT/"src/layout.cu", BUILD/"layout.ptx"
    if not ptx.exists() or ptx.stat().st_mtime < src.stat().st_mtime:
        tower.put(src)
        tower.container("nvcc", "--ptx", "-std=c++17", "-O3", "-arch=compute_89",
                        "layout.cu", "-o", "work/layout.ptx")
        tower.fetch("layout.ptx", ptx)


def bare_numpy():
    """For experiments that access the host-mounted corpus or the kernel interface."""
    if tower.run("python3", "-c", "import numpy;print(numpy.__version__)",
                 capture_output=True, text=True).stdout.strip() == "2.3.5":
        return
    raise RuntimeError("Unexpected version of NumPy on Tower")


def install_numpy():
    wheel = download(*NP_WHEEL)
    tower.put(wheel)
    tower.run("uv", "pip", "install", "--offline", "--no-index", "--no-deps", "--target",
              "work/pkg", "--python", "/usr/bin/python3", "./"+wheel.name)
    bare_numpy()


def stage(mode="demo"):
    native()
    files = [ROOT/f"tools/{name}.py" for name in DEMO]
    files += [BUILD/"libresident.so", BUILD/"layout.ptx", ROOT/"fixtures/lesson.npz", ROOT/"fixtures/hidden-256.hevc",
              ROOT/"models/learned.json", ROOT/"models/prose.model"]
    files += [ROOT/f"fixtures/{name}-256-8.ivf" for name in ("blur", "learned", "quarter", "inertia", "identity")]
    files += [ROOT/f"models/{name}.npz" for name in ("mnist", "robust", "textnet", "video")]
    if (ROOT/"models/stories.json").is_file():
        import story_models
        files.extend(story_models.files(ROOT/"models"))
    for name in ("story-shift.npz", "story-sequence.npz", "tricodec.npz"):
        if (ROOT/"models"/name).is_file():
            files.append(ROOT/"models"/name)
    if mode in ("digits", "full"):
        files.extend(data())
    if mode == "full":
        files += [BUILD/name for name in ("caps", "measure", "av1", "libmotion.so")]
        files += [ROOT/f"tools/{name}.py" for name in ("toy", "train_lm", "templates",
                                                       "prose", "reference", "benchmark", "bench_learning",
                                                       "overlap", "full_step", "hevc_templates", "shelf",
                                                       "train_folio", "board_guard", "bench_story",
                                                       "validate_story", "roof", "bench_folio", "story_probes",
                                                        "overlap_text", "compare_story", "train_chapter",
                                                         "passage_probes", "sample_panel", "stream_eval")]
        files += [ROOT/f"tests/{n}_checks.py" for n in ("gpu", "folio", "growth", "chapter", "graph", "rolling")]
        files += [p for p in sorted((ROOT/"fixtures").glob("*.hevc")) if p not in files]
        files += [p for p in sorted((ROOT/"fixtures").glob("*.ivf")) if p not in files]
    tower.put(*files)


def books():
    tower.put(ROOT/"tools/corpus.py")
    install_numpy()
    return tower.run("python3", "corpus.py", timeout=180, stdout=subprocess.PIPE).stdout


def hevc():
    """Only a fixed stream made locally from a synthetic test pattern is submitted."""
    subprocess.run(["make", "tinygrad"], cwd=ROOT, check=True, stdout=sys.stderr)
    install_numpy()
    wheel = download(*JIT_WHEEL)
    with zipfile.ZipFile(wheel) as z:
        (BUILD/"libnvJitLink.so.12").write_bytes(z.read("nvidia/nvjitlink/lib/libnvJitLink.so.12"))
    base = BUILD/"tinygrad"
    archive = BUILD/"tiny.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for part in ["tinygrad", "extra/hevc"]:
            for f in sorted((base/part).rglob("*")):
                if f.is_file() and not f.is_symlink() and "__pycache__" not in f.parts:
                    tar.add(f, arcname=str(f.relative_to(base)))
    ffmpeg = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    subprocess.run([*ffmpeg, "-f", "lavfi", "-i", "testsrc2=size=256x256:rate=10",
                    "-frames:v", "4", "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params",
                    "pools=1:log-level=error:ref=1:bframes=0:keyint=32:no-sao=1:weightp=0:ctu=32:frame-threads=1",
                    "-f", "hevc", "test.hevc"], check=True, cwd=BUILD)
    subprocess.run([*ffmpeg, "-i", "test.hevc", "-pix_fmt", "nv12", "-f", "rawvideo",
                    "test.nv12"], check=True, cwd=BUILD)
    tower.put(archive, BUILD/"libnvJitLink.so.12", BUILD/"test.hevc", BUILD/"test.nv12",
               ROOT/"tools/hevc_direct.py", ROOT/"tools/hevc_templates.py", *sorted((ROOT/"fixtures").glob("*.hevc")))
    tower.run("mkdir", "-p", "work/tinygrad")
    tower.run("tar", "-xzf", "tiny.tar.gz", "-C", "work/tinygrad")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["demo", "digits", "data", "samples", "full", "books", "hevc"])
    args = parser.parse_args()
    if args.mode == "books":
        sys.stdout.buffer.write(books())
    elif args.mode in ("hevc", "data", "samples"):
        globals()[args.mode]()
    else:
        stage(args.mode)
