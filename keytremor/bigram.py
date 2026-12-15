"""Word-pair model for the decoder: P(word | previous word) from corpus/bigrams.txt.

Witten-Bell interpolation with the unigram of corpus/words.txt:

    P(w | v) = (c(v, w) + T(v) * P(w)) / (c(v) + T(v))

c(v, w) is the pair count, c(v) the count of pairs starting with v, T(v) how many different words
follow v. A previous word never seen in a pair, or none (line start, after a period), gives P(w).
The result is mixed half and half with P(w) once more (MIX): ten novels miss most real pairs, and
an unseen pair after a common word costs so much that the decoder would merge two words into one
to dodge it ("to be self" → "to herself"). The mix caps that cost at log 2.
Listed words still share probability with out-of-list words exactly like lm.LM.word_logp.
The pairs come from public-domain novels (scripts/build_bigrams.py), never from the typing corpus.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from keytremor import lm as klm
from keytremor.paths import REPO

PAIRS = REPO / "corpus" / "bigrams.txt"
MIX = 0.5  # weight of the pair model against the plain unigram


@dataclass
class Bigrams:
    pairs: dict[str, dict[str, float]] = field(default_factory=dict)
    total: dict[str, float] = field(default_factory=dict)  # c(v)
    types: dict[str, int] = field(default_factory=dict)  # T(v)


def read(path: Path = PAIRS) -> Bigrams:
    """An empty Bigrams when the file is missing: the decoder then falls back to the unigram."""
    out = Bigrams()
    if not Path(path).exists():
        return out
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith("#"):
            a, b, n = line.split()
            out.pairs.setdefault(a, {})[b] = float(n)
            out.total[a] = out.total.get(a, 0.0) + float(n)
            out.types[a] = out.types.get(a, 0) + 1
    return out


@lru_cache(maxsize=1)
def default() -> Bigrams:
    return read()


def word_logp(model: klm.LM, bi: Bigrams, prev: str | None, word: str, listed: bool) -> float:
    """log P(word | prev): bigram-smoothed for listed words, character model for the rest."""
    oov = math.log(klm.P_OOV) + model.chars.word_logp(word)
    if not listed:
        return oov
    p = math.exp(model.unigram[word])
    if prev in bi.total:
        t = bi.types[prev]
        p = MIX * (bi.pairs[prev].get(word, 0.0) + t * p) / (bi.total[prev] + t) + (1 - MIX) * p
    return float(np.logaddexp(math.log(1 - klm.P_OOV) + math.log(p), oov))
