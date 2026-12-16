#!/usr/bin/env python3
"""Build corpus/words.txt (the LM word list) from public-domain Project Gutenberg books.

Word counts come from the books in scripts/gutenberg.py (Gutenberg's own top-100 list, minus any
book sharing a run of words with the typing corpus), never from corpus/v1.txt, so the LM knows
English, not the prompts. Every word seen at least MIN_COUNT times is kept. Runs once by hand;
the result is committed and the LM never touches the network.

    python scripts/build_words.py                 # download the books listed in gutenberg.BOOKS
    python scripts/build_words.py --books DIR     # use already-downloaded <id>.txt files
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import gutenberg
from gutenberg import REPO
from keytremor import corpus

MIN_COUNT = 3
MAX_WORDS = None  # no cap: measured on the 7 gyro sessions, 20k < 50k < all (61k) words


def count_words(texts) -> Counter:
    counts: Counter = Counter()
    for t in texts:
        # Apostrophes vanish when typed (no class for them): "don't" is typed "dont".
        t = re.sub(r"['’]", "", gutenberg.body(t))
        counts.update(w for w in re.split(r"[ .,]+", corpus.normalize(t)) if w)
    return counts


def render(counts: Counter, books: dict[int, str] | None = None) -> str:
    keep = [(w, c) for w, c in counts.most_common(MAX_WORDS) if c >= MIN_COUNT]
    head = ["# keytremor LM word list: word count, from these public-domain Project Gutenberg books:"]
    head += [f"#   {i}: {title}" for i, title in sorted((books or {}).items())]
    head += [f"# Built by scripts/build_words.py (min count {MIN_COUNT}, top {MAX_WORDS or 'all'}). "
             "Not derived from corpus/*.txt."]
    return "\n".join(head + [f"{w} {c}" for w, c in keep]) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--books", type=Path, help="directory with <id>.txt files (skip download)")
    p.add_argument("--out", type=Path, default=REPO / "corpus" / "words.txt")
    a = p.parse_args()
    texts = gutenberg.load(a.books)
    a.out.write_text(render(count_words(texts.values()), {i: gutenberg.BOOKS[i] for i in texts}))
    print(f"wrote {a.out} from {len(texts)} books")
    return 0


if __name__ == "__main__":
    sys.exit(main())
