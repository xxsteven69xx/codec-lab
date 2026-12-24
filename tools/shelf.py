"""Expand the Tower-only prose training set; retain the original tokenizer and splits.

Decode the two archives on the host under setpriv. Then tokenize locally inside
the offline container. The output copied off Tower is a manifest and counters;
neither passages nor arrays of token IDs belong in the project.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import random
import re
import shutil
import time

from prose import ROOT, OUT, VALID, TEST, EXCLUDE, select, title_key, log


SHELF = Path("work/shelf")
HELD = VALID | TEST
SOURCE = ("pre1919_exact", "pre1950_authors")
SKIP = re.compile(r"\b(?:poems?|poetical works|essays|encyclop[ae]+dia|memoirs of|"
                  r"complete works|dictionary|poetry|plays|speeches|magazine|"
                  r"correspondence|manual of|history of|encyclopedia)\b", re.I)


def fingerprint(body):
    # Detect reprints under a different cover. Sample substantial paragraphs
    # throughout a book, discarding punctuation, whitespace and capitalization.
    pieces = [p for p in body.split("\n") if len(p) >= 160]
    stride = max(1, len(pieces)//96)
    return {hashlib.blake2b(re.sub("[^a-z0-9]", "", p.lower()).encode(), digest_size=12).digest()
            for p in pieces[::stride][:128]}


def candidates(root, info, count):
    for bucket in SOURCE:
        with gzip.open(root/(bucket+".jsonl.gz"), "rt") as stream:
            for line in stream:
                obj = json.loads(line)
                k = str(obj["id"])
                r = info.get(k)
                count["read"] += 1
                if not r or r["bucket"] != bucket or k in HELD:
                    count["other"] += 1
                    continue
                if r["periodical"] or SKIP.search(r["title"]) or \
                        any(a in r["authors"].lower() for a in EXCLUDE):
                    count["metadata"] += 1
                    continue
                yield obj, False


def narrative(job):
    result = select(job)
    if not result:
        return None
    k, body = result
    # Favor continuous prose. Tables, OCR failures and scripts do poorly on
    # these tests regardless of the title. Retain a wide range of dialogue.
    n = len(body)
    if (body.count("\n") > n/44 or body.count(" ") < n/6.6 or
            sum(body.count(d) for d in "0123456789") > n/100 or
            body.count('"') < n/1100 or body.count(".") < n/260):
        return None
    return k, body, fingerprint(body)


def extract(root):
    from multiprocessing import Pool
    start = time.perf_counter()
    SHELF.mkdir(parents=True, exist_ok=True)
    with (root/"manifest.csv").open() as f:
        info = {r["id"]: r for r in csv.DictReader(f) if r["bucket"] in SOURCE}
    if not HELD <= info.keys():
        raise ValueError("Corpus manifest lacks a held-out book")
    # Compare the prior split to the same fixed manifest even on a fresh run.
    held = [r for r in json.loads((OUT/"index.json").read_text()) if r["split"] != "train"]
    if {r["id"] for r in held} != HELD:
        raise ValueError("Prepare the original split first")
    titles = {title_key(info[k]["title"]) for k in HELD}
    seen = set().union(*(fingerprint((OUT/(k+".txt")).read_text()) for k in HELD))
    ids = set()
    count, by_source = Counter(), Counter()
    rows = []
    with Pool(6) as pool:
        src = candidates(root, info, count)
        while batch := list(islice(src, 48)):
            for value in pool.map(narrative, batch, chunksize=2):
                if not value:
                    count["content"] += 1
                    continue
                k, body, marks = value
                r = info[k]
                title = title_key(r["title"])
                if k in ids or not title or title in titles:
                    count["title"] += 1
                    continue
                if len(marks) < 12 or len(marks & seen) > .06*len(marks):
                    count["paragraphs"] += 1
                    continue
                ids.add(k)
                titles.add(title)
                seen |= marks
                data = body.encode("ascii")
                (SHELF/(k+".txt")).write_bytes(data)
                rows.append(dict(id=k, title=r["title"].splitlines()[0], bucket=r["bucket"],
                                 characters=len(data), sha256=hashlib.sha256(data).hexdigest()))
                by_source[r["bucket"]] += 1
                count["train"] += 1
    if len(rows) < 1000:
        raise RuntimeError("Unexpectedly short corpus")
    (SHELF/"books.json").write_text(json.dumps(rows, separators=(",", ":")))
    log(stage="extract", counts=count, sources=by_source, characters=sum(r["characters"] for r in rows),
        seconds=time.perf_counter()-start)


class Overlap:
    """Exact contiguous 32-token match at every 16th training position.

    Any shared contiguous passage of 47 or more tokens is guaranteed to hit.
    Do not include BOS/EOS, nor any shingles crossing book boundaries.
    """
    def __init__(self, books):
        self.held = set()
        for buf in books:
            self.held.update(buf[i:i+64] for i in range(0, len(buf)-63, 2))

    def matches(self, data):
        return sum(data[i:i+64] in self.held for i in range(0, len(data)-63, 32))


def audit():
    rows = json.loads((OUT/"index.json").read_text())
    held = [r for r in rows if r["split"] != "train"]
    if len(held) != len(HELD) or {r["id"] for r in held} != HELD:
        raise RuntimeError("Unexpected validation or test IDs")
    def passages():
        for r in held:
            with (OUT/(r["split"]+".bin")).open("rb") as stream:
                stream.seek((r["offset"]+1)*2)
                yield stream.read((r["tokens"]-2)*2)
    compare = Overlap(passages())
    old = []
    count = 0
    with (OUT/"train.bin").open("rb") as stream:
        for r in rows:
            if r["split"] != "train":
                continue
            count += 1
            stream.seek((r["offset"]+1)*2)
            n = compare.matches(stream.read((r["tokens"]-2)*2))
            if n:
                old.append(dict(id=r["id"], matches=n))
    log(stage="audit", split="prose", books=count, exact_held_shingles=len(compare.held),
        guaranteed_length=47, matches=old)
    return compare, held


def encode(shards):
    import numpy as np
    import sentencepiece as sp
    start = time.perf_counter()
    tokenizer = OUT/"prose.model"
    spm = sp.SentencePieceProcessor(model_file=str(tokenizer))
    if spm.get_piece_size() != 8192 or spm.piece_to_id("<p>") != 4:
        raise ValueError("Incompatible tokenizer")
    rows = json.loads((SHELF/"books.json").read_text())
    random.Random(625901).shuffle(rows)
    compare, index = audit()
    for name in ("prose.model", "val.bin", "test.bin"):
        shutil.copyfile(OUT/name, SHELF/name)
    discarded = []
    total = 0
    for piece in range(shards):
        name = f"train-{piece:02}"
        order = rows[piece::shards]
        n = bad = books = 0
        digest = hashlib.sha256()
        temp = SHELF/(name+".tmp")
        with temp.open("wb") as out:
            for j in range(0, len(order), 12):
                group = order[j:j+12]
                text = []
                for r in group:
                    data = (SHELF/(r["id"]+".txt")).read_bytes()
                    if hashlib.sha256(data).hexdigest() != r["sha256"]:
                        raise RuntimeError("Book changed")
                    text.append(data.decode("ascii").replace("\n", "<p>"))
                ids = spm.encode(text, out_type=int, add_bos=True, add_eos=True, num_threads=6)
                for r, seq in zip(group, ids, strict=True):
                    a = np.asarray(seq, dtype="<i2")
                    buf = a.tobytes()
                    matches = compare.matches(buf[2:-2])
                    if matches:
                        discarded.append(dict(id=r["id"], matches=matches))
                        continue
                    index.append(dict(**r, split="train", shard=piece, offset=n, tokens=len(a)))
                    bad += int(np.count_nonzero(a == 0))
                    books += 1
                    n += len(a)
                    out.write(buf)
                    digest.update(buf)
        temp.replace(SHELF/(name+".bin"))
        total += n
        log(stage="shard", shard=piece, tokens=n, books=books, unknown=bad, sha256=digest.hexdigest(),
            seconds=time.perf_counter()-start)
    manifest = json.dumps(index, separators=(",", ":")).encode()
    (SHELF/"index.json").write_bytes(manifest)
    Path("work/shelf-index.json").write_bytes(manifest)
    log(stage="tokens", train_tokens=total, train_books=len(index)-len(HELD), shards=shards,
        rejected_overlaps=discarded, tokenizer=hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        index=hashlib.sha256(manifest).hexdigest(), seconds=time.perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("extract", "encode", "audit"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--shards", type=int, choices=range(2, 17), default=6)
    a = p.parse_args()
    if a.mode == "extract":
        extract(a.root)
    elif a.mode == "encode":
        encode(a.shards)
    else:
        audit()
