"""Install just the two large language checkpoints from a verified release or local ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/xxsteven69xx/codec-lab/releases/download/v1.0.0/codec-lab.zip"


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path.name}. Existing files are never overwritten.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="Local codec-lab.zip (default: GitHub release)")
    archive = parser.parse_args().archive
    models = ROOT / "models"
    catalog = json.loads((models / "stories.json").read_text())["models"]
    missing = {}
    for name in ("folio", "novel"):
        dest = models / (name + ".npz")
        expected = catalog[name]["sha256"]
        if dest.exists():
            check(dest, expected)
        else:
            missing[dest] = expected
    if not missing:
        print("Both language checkpoints verified.")
        return
    with tempfile.TemporaryDirectory(dir=models) as tmp:
        if archive is None:
            print("Downloading the full v1.0.0 release (~250 MiB)…", flush=True)
            archive = Path(tmp) / "codec-lab.zip"
            with urllib.request.urlopen(URL, timeout=90) as src, archive.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024*1024)
        with zipfile.ZipFile(archive) as release:
            for dest, digest in missing.items():
                member = release.getinfo("codec-lab/models/" + dest.name)
                if member.file_size > 200_000_000:
                    raise ValueError(f"Unexpected size: {dest.name}")
                part = Path(tmp) / dest.name
                with release.open(member) as src, part.open("xb") as out:
                    shutil.copyfileobj(src, out, length=1024*1024)
                check(part, digest)
        for dest in missing:
            dest.hardlink_to(Path(tmp) / dest.name)
            print("Verified and installed", dest.name)


if __name__ == "__main__":
    main()
