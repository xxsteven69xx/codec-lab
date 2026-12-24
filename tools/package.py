"""Make an offline release, then reread and verify every member."""
import hashlib
from pathlib import Path
import shutil
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

import story_models


ROOT = Path(__file__).resolve().parents[1]
DIRS = ("experiments", "fixtures", "licenses", "models", "results", "src", "tests", "tools", "web")
FILES = ("Makefile", "README.md", "LICENSE", "THIRD_PARTY.md", "tokens.css")
TYPES = {".c", ".cpp", ".cu", ".hpp", ".py", ".patch", ".css", ".cjs", ".js", ".html",
         ".woff2", ".png", ".txt", ".md", ".json", ".jsonl", ".npz", ".model", ".ivf", ".hevc"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    story_models.files(ROOT/"models")
    files = [ROOT/f for f in FILES]
    for d in DIRS:
        files.extend(p for p in (ROOT/d).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix in TYPES)
    if any(p.is_symlink() or p.resolve() != p for p in files):
        raise ValueError("Release members must be ordinary files")
    hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}
    sums = ROOT/"SHA256SUMS"
    sums.write_text("".join(f"{h}  {k}\n" for k, h in hashes.items()))
    hashes[sums.name] = digest(sums)
    dest = ROOT/"codec-lab.zip"
    tmp = dest.with_suffix(".zip.part")
    with ZipFile(tmp, "w") as z:
        for name in hashes:
            f = ROOT/name
            info = ZipInfo("codec-lab/"+name, date_time=(2026, 12, 24, 0, 0, 0))
            info.external_attr = (0o100644 << 16)
            info.compress_type = ZIP_STORED if f.suffix in (".npz", ".woff2") else ZIP_DEFLATED
            with f.open("rb") as src, z.open(info, "w") as dst:
                shutil.copyfileobj(src, dst, length=2**20)
    with ZipFile(tmp) as z:
        if len(z.infolist()) != len(hashes):
            raise IOError("Archive member count changed")
        for name, expected in hashes.items():
            with z.open("codec-lab/"+name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise IOError(f"Bad archive member: {name}")
    tmp.replace(dest)
    value = digest(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{value}  {dest.name}\n")
    print(dest, dest.stat().st_size, "bytes,", len(hashes), "verified members,", value)


if __name__ == "__main__":
    main()
