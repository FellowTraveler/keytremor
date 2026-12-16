"""Word-pair decoder: keytremor.wordbeam's dynamic program with the previous word in its state.

wordbeam scores each word alone (unigram), so "the of" costs the same as "of the". Here a state is
(position, kind, previous word) and a word is scored with P(word | previous word) (keytremor.bigram).
A period forgets the previous word (pairs never cross a sentence end); a comma keeps it.

The DP cannot keep every listed word for every span, so each letter span keeps its TOPK listed words
by classifier + unigram score (the ones wordbeam would rank first), plus the out-of-list word made of
the classifier's top letters; each position keeps its BEAM best states. Like wordbeam, every
keystroke yields exactly one character.

Measured on the 7 gyro sessions (leave one session out, rescnn+aug, 3 seeds): character accuracy
after the LM 87.9% with wordbeam, 89.2% with this decoder; with AdaBN (models/adapt.py) 90.2% and
91.5%. With the larger word list of 2026-12-16 (scripts/gutenberg.py): 91.0%, and 93.0% with AdaBN.
Shipped constants, nothing tuned on these sessions.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from keytremor import bigram
from keytremor import lm as klm
from keytremor import wordbeam as wb

TOPK, BEAM = 8, 24


def candidates(logp: np.ndarray, lex: wb.Lexicon) -> dict[tuple[int, int], list[tuple[float, str, bool]]]:
    """(i, j) -> [(sum of letter log-probabilities, word, listed?)] for every span up to MAX_WORD."""
    m, letters = len(logp), logp[:, :26]
    top = letters.argmax(axis=1)
    out: dict[tuple[int, int], list[tuple[float, str, bool]]] = {}
    for n in range(1, min(wb.MAX_WORD, m) + 1):
        starts = m - n + 1
        if n in lex.idx:
            emit = sum(letters[k:k + starts][:, lex.idx[n][:, k]] for k in range(n))  # (starts, V_n)
            score, k = emit + klm.LM_WEIGHT * lex.prior[n][None, :], min(TOPK, len(lex.words[n]))
            # partition, then sort only the k kept: a full sort of ~10k words per span dominated
            part = np.argpartition(-score, k - 1, axis=1)[:, :k]
            best = np.take_along_axis(part, np.argsort(-np.take_along_axis(score, part, 1), axis=1), 1)
        for i in range(starts):
            oov = "".join(chr(97 + c) for c in top[i:i + n])
            cand = [(float(letters[np.arange(i, i + n), top[i:i + n]].sum()), oov, False)]
            if n in lex.idx:
                cand += [(float(emit[i, a]), lex.words[n][a], True) for a in best[i]]
            out[(i, i + n)] = cand
    return out


def delimiters(states: list[dict], i: int, key: tuple, score: float, logp: np.ndarray) -> None:
    """Every delimiter at keystroke i, from state key = (kind, previous word)."""
    kind, prev = key
    for c, j in wb.DELIMS.items():
        s = score + logp[i, j] + klm.LM_WEIGHT * math.log(wb.delim_trans(kind, c))
        nk = (wb.SPACE, prev) if c == " " else (wb.PUNCT, None if c == "." else prev)
        if s > states[i + 1].get(nk, (-np.inf,))[0]:
            states[i + 1][nk] = (s, (i, key, c))


def words(states: list[dict], i: int, key: tuple, score: float, spans: dict, prior) -> None:
    """Every word starting at keystroke i, from a state that is not itself a word.
    prior(prev, word, listed) -> log P(word | prev)."""
    kind, prev = key
    bonus = klm.LM_WEIGHT * math.log(klm.P_LETTER_AFTER_PUNCT) if kind == wb.PUNCT else 0.0
    for j in range(i + 1, min(len(states) - 1, i + wb.MAX_WORD) + 1):
        for emit, word, listed in spans[(i, j)]:
            s = score + bonus + emit + klm.LM_WEIGHT * prior(prev, word, listed)
            if s > states[j].get((wb.WORD, word), (-np.inf,))[0]:
                states[j][(wb.WORD, word)] = (s, (i, key, word))


def decode_text(p: np.ndarray, lm: klm.LM | None = None, bi: bigram.Bigrams | None = None) -> str:
    """Best text for (m, 29) character probabilities: exactly m characters."""
    lm, bi = lm or klm.default(), bi if bi is not None else bigram.default()
    lex = wb.default_lexicon() if lm is klm.default() else wb.lexicon(lm)
    m = len(p)
    if not m:
        return ""
    logp = np.log(np.maximum(p, klm.FLOOR))
    spans = candidates(logp, lex)
    # the same (previous word, word) pair recurs across states and positions: score it once
    prior = lru_cache(maxsize=None)(lambda prev, word, listed: bigram.word_logp(lm, bi, prev, word, listed))
    states: list[dict] = [{} for _ in range(m + 1)]  # (kind, previous word) -> (score, back)
    states[0][(wb.START, None)] = (0.0, None)
    for i in range(m + 1):
        for key, (score, _) in sorted(states[i].items(), key=lambda kv: -kv[1][0])[:BEAM]:
            if i < m:
                delimiters(states, i, key, score, logp)
            if key[0] != wb.WORD:
                words(states, i, key, score, spans, prior)
    pos, key, parts = m, max(states[m], key=lambda k: states[m][k][0]), []
    while pos > 0:
        pos, key, piece = states[pos][key][1]
        parts.append(piece)
    return "".join(reversed(parts))
