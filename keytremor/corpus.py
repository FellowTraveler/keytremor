"""Fixed typing corpus: load, normalize to the 31 key classes, split into prompts."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

from keytremor.paths import REPO

CORPUS_DIR = REPO / "corpus"
DEFAULT_ID = "v1"
ALLOWED = set("abcdefghijklmnopqrstuvwxyz .,")

# Punctuation outside the 31 classes is folded onto the nearest typed key.
FOLD = {";": ",", ":": ",", "!": ".", "?": ".", "-": " ", "\n": " ", "\t": " "}


def normalize(text: str) -> str:
    """Lowercase, fold punctuation, drop anything outside the classes, collapse spaces."""
    text = "".join(FOLD.get(c, c) for c in text.lower())
    text = "".join(c for c in text if c in ALLOWED)
    return re.sub(" +", " ", text).strip()


def path(corpus_id: str = DEFAULT_ID) -> Path:
    return CORPUS_DIR / f"{corpus_id}.txt"


def load(corpus_id: str = DEFAULT_ID) -> str:
    """The shipped corpus text. Already normalized; normalize again to be safe."""
    return normalize(path(corpus_id).read_text())


def prompts(text: str, width: int = 60) -> list[str]:
    """Split corpus text into prompt lines of at most `width` characters, on word breaks."""
    return textwrap.wrap(text, width=width, break_long_words=False)


def class_counts(text: str, width: int = 60) -> dict[str, int]:
    """Key-down count per class when every prompt line is copied exactly and ended with Enter
    (⏎). Backspace is not counted: it only comes from the typist's own corrections."""
    from keytremor import keys

    lines = prompts(text, width)
    out = {c: 0 for c in keys.CLASSES if c != keys.BACKSPACE}
    for line in lines:
        for ch in line:
            out[ch] += 1
    out[keys.ENTER] += len(lines)
    return out


def class_shares(text: str, width: int = 60) -> dict[str, float]:
    counts = class_counts(text, width)
    total = sum(counts.values())
    return {c: n / total for c, n in counts.items()}
