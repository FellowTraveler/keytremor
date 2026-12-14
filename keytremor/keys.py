"""Key events from kt-keytap, macOS keycodes → 31 class labels (per keyboard layout), and the hand map.

Classes: a–z, space, period, comma, enter and backspace. Backspace has its own class so the
attack (and the bench) can tell when the typist corrects themselves; see keytremor/edits.py.

Layouts: a class is the CHARACTER the key types on the typist's layout, so models,
LM and word scoring all use real letters. Keycodes are physical positions; `us` and
`fr-azerty` (Mac French) differ on a/q, z/w, m and the punctuation keys. A session's layout
comes from meta.json `layout`, else detect_layout() votes on kt-keytap's typed-char column.
"""

from __future__ import annotations

import csv
import string
from pathlib import Path

import numpy as np

ENTER, BACKSPACE = "⏎", "⌫"
CLASSES: list[str] = list(string.ascii_lowercase) + [" ", ".", ",", ENTER, BACKSPACE]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}

# macOS virtual keycodes (kVK_ANSI_*), US layout.
US: dict[int, str] = {
    0: "a", 11: "b", 8: "c", 2: "d", 14: "e", 3: "f", 5: "g", 4: "h", 34: "i", 38: "j",
    40: "k", 37: "l", 46: "m", 45: "n", 31: "o", 35: "p", 12: "q", 15: "r", 1: "s", 17: "t",
    32: "u", 9: "v", 13: "w", 7: "x", 16: "y", 6: "z",
    49: " ", 47: ".", 43: ",",
    36: ENTER,  # return
    76: ENTER,  # keypad enter
    51: BACKSPACE,  # delete (backspace)
    117: BACKSPACE,  # forward delete
}
KEYCODES = US  # default layout (kept for older callers)

# Mac French AZERTY: same physical keys, different characters. 43 types ';' and shift-43 '.',
# so it is the period key; 47 types ':' (not a class).
FR_AZERTY: dict[int, str] = {k: v for k, v in US.items() if k != 47} | {
    12: "a", 0: "q", 13: "z", 6: "w", 41: "m", 46: ",", 43: ".",
}
LAYOUTS: dict[str, dict[int, str]] = {"us": US, "fr-azerty": FR_AZERTY}
DEFAULT_LAYOUT = "us"
# Shifted characters that still name a class (AZERTY shift-';' = '.').
_SHIFTED = {";": "."}

LEFT = set("qwertasdfgzxcvb")
RIGHT = set("yuiophjklnm.,") | {ENTER, BACKSPACE}
THUMB = {" "}

EVENT_DTYPE = np.dtype([("t_ns", "<u8"), ("down", "?"), ("keycode", "<i4"), ("label", "<i2")])


def label(keycode: int, layout: str = DEFAULT_LAYOUT) -> str | None:
    """Class label for a keycode on a layout, or None if the key is outside the 31 classes."""
    return LAYOUTS[layout].get(int(keycode))


def class_index(keycode: int, layout: str = DEFAULT_LAYOUT) -> int:
    """Class index for a keycode, -1 if not one of the 31 classes."""
    lab = label(keycode, layout)
    return CLASS_INDEX[lab] if lab is not None else -1


def detect_layout(rows) -> str:
    """Layout whose labels best match the typed-char column of kt-keytap rows (majority vote on
    key-downs; only keys where the layouts disagree count). Ties / no chars → DEFAULT_LAYOUT."""
    votes = dict.fromkeys(LAYOUTS, 0)
    for row in rows:
        if len(row) < 4 or row[1] != "down" or not row[3]:
            continue
        try:
            code = int(row[2])
        except ValueError:
            continue
        char = row[3].lower()
        char = _SHIFTED.get(char, char)
        for name, table in LAYOUTS.items():
            votes[name] += table.get(code) == char
    return max(votes, key=lambda n: (votes[n], n == DEFAULT_LAYOUT))


def hand(lab: str) -> str:
    """'L', 'R' or 'T' (thumb) for a class label."""
    if lab in LEFT:
        return "L"
    if lab in RIGHT:
        return "R"
    if lab in THUMB:
        return "T"
    raise ValueError(f"unknown label {lab!r}")


def parse_rows(rows, layout: str | None = None) -> np.ndarray:
    """Parse kt-keytap CSV rows (t_ns,down|up,keycode,char[,ev_ts[,rep]]) into EVENT_DTYPE.

    layout=None: detect it from the rows' typed characters (detect_layout).
    OS auto-repeat key-downs (rep == 1, key held) are dropped: they have no physical keystroke.
    """
    rows = list(rows)
    layout = layout or detect_layout(rows)
    out = []
    for row in rows:
        if len(row) < 3 or row[1] not in ("down", "up"):
            continue
        if len(row) >= 6 and row[5].strip() == "1":
            continue
        try:
            t, code = int(row[0]), int(row[2])
        except ValueError:
            continue
        out.append((t, row[1] == "down", code, class_index(code, layout)))
    return np.array(out, dtype=EVENT_DTYPE)


def parse_lines(lines, layout: str | None = None) -> np.ndarray:
    return parse_rows(csv.reader(lines), layout)


def read_rows(path: Path) -> list[list[str]]:
    with open(path, newline="") as f:
        return list(csv.reader(f))


def load_csv(path: Path, layout: str | None = None) -> np.ndarray:
    return parse_rows(read_rows(path), layout)


def keydowns(events: np.ndarray) -> np.ndarray:
    """Only key-down events that map to one of the 31 classes."""
    return events[events["down"] & (events["label"] >= 0)]
