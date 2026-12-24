"""Prepare a larger English fiction corpus on Tower; only metadata leaves the host.

Run `extract` on the host under setpriv and `encode` in the offline container.
The tokenizer, like the transformer, is trained from scratch on the training split.
"""
import argparse
import csv
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import random
import re
import time
import unicodedata

ROOT = Path("/data/pre1950")
OUT = Path("work/prose")
VALID = {"10029", "2641", "289"}
TEST = {"10007", "10082", "113", "4517", "105"}
EXCLUDE = ("le fanu, joseph", "rees, arthur", "watson, john r.", "magnay, william",
           "forster, e. m.", "grahame, kenneth", "burnett, frances", "wharton, edith", "austen, jane")
TRANSLATE = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "—": "--",
                           "–": "-", "…": "...", "_": "", "\u00a0": " ", "\r": ""})
UNWANTED = re.compile(r"gutenberg|distributed proof|illustration|^produced by |^transcriber|"
                      r"^copyright|ebook|https?://|www\.|^\[footnote", re.I)


def log(**x):
    print(json.dumps(x), flush=True)


def clean(s):
    s = s.translate(TRANSLATE)
    if not s.isascii():
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[\x00-\x09\x0b-\x1f\x7f]+", " ", s)
    paragraphs = []
    for p in re.split(r"\n\s*\n", s):
        p = " ".join(p.split())
        if not p or (len(p) < 1200 and UNWANTED.search(p)):
            continue
        if len(p) < 140 and (p.isupper() or not any(c.islower() for c in p)):
            continue
        if len(p) > 12000 or (len(p) < 250 and p.count(".") > 18):
            continue
        paragraphs.append(p)
    # Trim tables of contents, printer credits, etc., with a conservative rule.
    prose = [i for i, p in enumerate(paragraphs) if len(p) > 110 and p.count(" ") > 14]
    if not prose:
        return ""
    return "\n".join(paragraphs[prose[0]:prose[-1]+3])


def title_key(title):
    return re.sub("[^a-z0-9]", "", re.split(r"[\n;:]", title.lower(), 1)[0])


def select(job):
    """Filter for narrative/dialogue well before training. Do not read test scores."""
    obj, fixed = job
    s, m = obj["text"], obj["metadata"]
    if m["language"] != "en" or m["license"] != "Public Domain":
        return None
    if not fixed:
        n = len(s)
        if not 95000 <= n <= 1350000:
            return None
        # Skip reference works, essays, drama in verse and most poetry.
        low = s.lower()
        if (low.count(" said ") < n/9400 or low.count(" the ") < n/240 or
            low.count(" he ")+low.count(" she ")+low.count(" i ") < n/600 or
            low.count("\n") > n/31 or low.count(" ")+low.count("\n") < n/7):
            return None
        quotes = s.count('"')+s.count("“")+s.count("”")
        if quotes < n/410 and low.count(" said ") < n/2800:
            return None
    body = clean(s)
    if not fixed and len(body) < 88000:
        return None
    return str(obj["id"]), body


def extract(root, target):
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    with (root/"manifest.csv").open() as f:
        info = {r["id"]: r for r in csv.DictReader(f) if r["bucket"] == "pre1919_exact"}
    held = VALID | TEST
    assert held <= info.keys()
    titles = {title_key(info[k]["title"]) for k in held}
    start = time.perf_counter()
    rows, seen, n = [], set(), 0
    def candidates(stream):
        for line in stream:
            obj = json.loads(line)
            k = str(obj["id"])
            if k not in info:
                continue
            r = info[k]
            if k in held:
                yield obj, True
            elif n < target and not r["periodical"] and not any(a in r["authors"].lower() for a in EXCLUDE):
                yield obj, False
            if n >= target and found == held:
                return
    found = set()
    with gzip.open(root/"pre1919_exact.jsonl.gz", "rt") as stream, Pool(6) as pool:
        src = candidates(stream)
        while batch := list(islice(src, 48)):
            for result in pool.map(select, batch, chunksize=2):
                if not result:
                    continue
                k, body = result
                r = info[k]
                title = title_key(r["title"])
                digest = hashlib.sha256(body.encode("ascii")).hexdigest()
                split = "val" if k in VALID else "test" if k in TEST else "train"
                if split == "train":
                    if n >= target or not title or title in titles or digest in seen or k in found:
                        continue
                    titles.add(title)
                    n += len(body)
                else:
                    found.add(k)
                seen.add(digest)
                (OUT/(k+".txt")).write_text(body, encoding="ascii")
                rows.append(dict(id=k, split=split, characters=len(body), sha256=digest,
                                 title=r["title"].splitlines()[0]))
    if found != held or n < target:
        raise ValueError(f"Incomplete corpus: {n} chars, missing held-out IDs {held-found}")
    (OUT/"books.json").write_text(json.dumps(rows))
    log(stage="extract", books=len(rows), train_characters=n, seconds=time.perf_counter()-start)


def text(k):
    return (OUT/(k+".txt")).read_text(encoding="ascii").replace("\n", "<p>")


def encode():
    import numpy as np
    import sentencepiece as sp
    start = time.perf_counter()
    rows = json.loads((OUT/"books.json").read_text())
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate book IDs")
    train = [r["id"] for r in rows if r["split"] == "train"]
    random.Random(2049).shuffle(train)
    def sentences():
        # Sample across many books. Identical input order on replay.
        for k in train[:1800]:
            paragraphs = text(k).split("<p>")
            offset = max(len(paragraphs)//3, 0)
            yield from (p for p in paragraphs[offset:offset+55] if 5 <= len(p) < 3000)
    model = OUT/"prose"
    sp.SentencePieceTrainer.train(sentence_iterator=sentences(), model_prefix=str(model),
        vocab_size=8192, model_type="bpe", character_coverage=1.0, num_threads=4,
        normalization_rule_name="identity", add_dummy_prefix=False, split_digits=True,
        unk_id=0, bos_id=1, eos_id=2, pad_id=3, user_defined_symbols=["<p>"],
        shuffle_input_sentence=False, max_sentence_length=4096, minloglevel=2)
    spm = sp.SentencePieceProcessor(model_file=str(model)+".model")
    assert spm.get_piece_size() == 8192 and spm.piece_to_id("<p>") == 4
    log(stage="tokenizer", vocab=spm.get_piece_size(), version=sp.__version__,
        seconds=time.perf_counter()-start)
    for split, order in [("val", sorted(VALID)), ("test", sorted(TEST)), ("train", train)]:
        total, bad = 0, 0
        digest = hashlib.sha256()
        with (OUT/(split+".bin")).open("wb") as out:
            for j in range(0, len(order), 12):
                group = order[j:j+12]
                # SentencePiece can process multiple books in native threads.
                ids = spm.encode([text(k) for k in group], out_type=int, add_bos=True, add_eos=True,
                                 num_threads=6)
                for k, seq in zip(group, ids, strict=True):
                    a = np.asarray(seq, dtype="<i2")
                    bad += int(np.count_nonzero(a == 0))
                    by_id[k].update(offset=total, tokens=len(a))
                    total += len(a)
                    buf = a.tobytes()
                    digest.update(buf)
                    out.write(buf)
        log(stage="tokens", split=split, books=len(order), tokens=total, unknown=bad,
            sha256=digest.hexdigest(), seconds=time.perf_counter()-start)
    (OUT/"index.json").write_text(json.dumps(rows, separators=(",", ":")))
    # Only the tokenizer and metadata are collected; the source and bins stay here.
    Path("work/prose.model").write_bytes((OUT/"prose.model").read_bytes())
    Path("work/prose-index.json").write_bytes((OUT/"index.json").read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("extract", "encode"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--characters", type=int, default=1_800_000_000)
    args = p.parse_args()
    extract(args.root, args.characters) if args.mode == "extract" else encode()
