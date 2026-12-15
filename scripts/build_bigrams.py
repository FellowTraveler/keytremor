#!/usr/bin/env python3
"""Build corpus/bigrams.txt (word pairs for the LM) from the books build_words.py uses.

Same public-domain Project Gutenberg novels, same normalisation, never the typing corpus. Pairs
do not cross a sentence end ('.') but do cross commas, which the decoder treats the same way. Only
pairs of listed words (corpus/words.txt) seen at least MIN_COUNT times are kept.

    python scripts/build_bigrams.py                 # download the books
    python scripts/build_bigrams.py --books DIR     # use already-downloaded <id>.txt files
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import build_words as bw

sys.path.insert(0, str(bw.REPO))
from keytremor import corpus, lm  # noqa: E402

MIN_COUNT = 3


def count_pairs(texts) -> Counter:
    counts: Counter = Counter()
    for t in texts:
        t = corpus.normalize(re.sub(r"['’]", "", bw.body(t)))
        for sentence in t.split("."):
            ws = [w for w in re.split(r"[ ,]+", sentence) if w]
            counts.update(zip(ws, ws[1:]))
    return counts


def render(counts: Counter, listed) -> str:
    keep = [(a, b, c) for (a, b), c in counts.most_common() if c >= MIN_COUNT and a in listed and b in listed]
    head = ["# keytremor LM word pairs: first second count, from these public-domain Project Gutenberg books:"]
    head += [f"#   {i}: {title}" for i, title in sorted(bw.BOOKS.items())]
    head += [f"# Built by scripts/build_bigrams.py (min count {MIN_COUNT}, both words in corpus/words.txt). "
             "Not derived from corpus/*.txt."]
    return "\n".join(head + [f"{a} {b} {c}" for a, b, c in keep]) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--books", type=Path, help="directory with <id>.txt files (skip download)")
    p.add_argument("--out", type=Path, default=bw.REPO / "corpus" / "bigrams.txt")
    a = p.parse_args()
    texts = [(a.books / f"{i}.txt").read_text(errors="replace") if a.books else bw.fetch(i) for i in bw.BOOKS]
    a.out.write_text(render(count_pairs(texts), lm.read_words()))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
