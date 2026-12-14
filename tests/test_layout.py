"""Keyboard layouts: AZERTY labels, detection, and the session/edits paths using them."""

import json

from keytremor import dataset, edits, keys

# Mac French AZERTY key-downs: (keycode, typed char).
AZERTY = [(12, "a"), (0, "q"), (13, "z"), (6, "w"), (41, "m"), (46, ","), (43, "."), (14, "e"),
          (49, " "), (36, "")]
US = [(0, "a"), (12, "q"), (6, "z"), (13, "w"), (46, "m"), (43, ","), (47, "."), (14, "e")]


def rows(pairs, t0=1000):
    out = []
    for i, (code, ch) in enumerate(pairs):
        t = t0 + 100 * i
        out += [[str(t), "down", str(code), ch, str(t), "0"], [str(t + 50), "up", str(code), ch, str(t + 50), "0"]]
    return out


def test_azerty_labels_are_real_characters():
    for code, ch in AZERTY[:7]:
        assert keys.label(code, "fr-azerty") == ch
    assert keys.label(47, "fr-azerty") is None  # ':' is not a class
    assert set(keys.FR_AZERTY.values()) == set(keys.CLASSES)


def test_hand_is_physical_on_both_layouts():
    for code in (12, 0, 13, 6):  # all left-hand keys on both layouts
        assert keys.hand(keys.label(code, "us")) == keys.hand(keys.label(code, "fr-azerty")) == "L"
    assert keys.hand(keys.label(41, "fr-azerty")) == "R"


def test_detect_layout():
    assert keys.detect_layout(rows(AZERTY)) == "fr-azerty"
    assert keys.detect_layout(rows(US)) == "us"
    assert keys.detect_layout(rows([(14, "e"), (49, " ")])) == "us"  # tie → default
    assert keys.detect_layout([]) == "us"
    assert keys.detect_layout(rows([(43, ";")] * 3 + [(12, "a")])) == "fr-azerty"  # unshifted ';'


def test_parse_rows_detects_and_keeps_m_key():
    ev = keys.keydowns(keys.parse_rows(rows(AZERTY)))
    labels = [keys.CLASSES[i] for i in ev["label"]]
    assert labels == ["a", "q", "z", "w", "m", ",", ".", "e", " ", keys.ENTER]
    forced = keys.keydowns(keys.parse_rows(rows(AZERTY), "us"))
    assert keys.CLASSES[forced["label"][0]] == "q"


def test_session_and_edits_use_layout(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    with open(d / dataset.KEYS_FILE, "w") as f:
        f.writelines(",".join(r) + "\n" for r in rows(AZERTY))
    downs = edits.read_keydowns(d / dataset.KEYS_FILE)
    assert [k.label for k in downs[:5]] == ["a", "q", "z", "w", "m"]
    # meta.json layout overrides detection
    (d / dataset.META_FILE).write_text(json.dumps({"layout": "us"}))
    downs, _ = edits.annotate(d)
    assert downs[0].label == "q"
