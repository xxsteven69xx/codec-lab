"""Exact book boundaries, with optional removal of windows touching training text."""
import json


def audit(data, rows, strict):
    if not strict:
        return {}
    record = json.loads((data/"overlap.json").read_text())
    if record["minimum"] != 32 or record["stride"] != 1:
        raise ValueError("Run the exact 32-token overlap scan before strict evaluation")
    covered = record["intervals"]
    for row in rows:
        if row["id"] not in covered:
            raise ValueError("No overlap audit for this book")
        for a, b in covered[row["id"]]:
            if not 0 <= a < b <= row["tokens"]-2:
                raise ValueError("Invalid training overlap interval")
    return covered


def chunks(targets, window, intervals=()):
    """Return contiguous (first target, count) spans safe for causal evaluation.

    Audit intervals count the book's text only, excluding BOS and EOS. A
    target with text index k is the input at k+1, so remove every window
    from floor(a/window) through floor(b/window) for [a,b). Evaluators must
    clear all cached features, keys and values between the returned spans.
    """
    if targets <= 0 or window <= 0:
        raise ValueError("Use a positive target count and context")
    omitted = set()
    for a, b in intervals:
        if not 0 <= a < b:
            raise ValueError("Invalid overlap range")
        omitted.update(range(a//window, b//window+1))
    blocks = []
    start = 0
    for i in sorted(omitted):
        if i*window >= targets:
            break
        if i*window > start:
            blocks.append((start, i*window-start))
        start = (i+1)*window
    if start < targets:
        blocks.append((start, targets-start))
    return blocks
