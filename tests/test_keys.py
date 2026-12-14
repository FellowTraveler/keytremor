import numpy as np
import pytest

from keytremor import keys


def test_thirty_classes_all_reachable():
    assert len(keys.CLASSES) == 31
    assert set(keys.KEYCODES.values()) == set(keys.CLASSES)


def test_keycode_labels():
    assert keys.label(0) == "a"
    assert keys.label(49) == " "
    assert keys.label(36) == keys.label(76) == keys.ENTER
    assert keys.label(51) == keys.label(117) == keys.BACKSPACE
    assert keys.label(122) is None  # F1
    assert keys.class_index(6) == keys.CLASSES.index("z")
    assert keys.class_index(122) == -1


def test_hands_cover_every_class():
    hands = {c: keys.hand(c) for c in keys.CLASSES}
    assert hands["f"] == "L" and hands["j"] == "R" and hands[" "] == "T"
    assert hands["b"] == "L" and hands["y"] == "R"
    assert set(hands.values()) == {"L", "R", "T"}
    with pytest.raises(ValueError):
        keys.hand("!")


def test_parse_lines_handles_quoted_comma_and_garbage():
    lines = [
        "1000,down,43,\",\",77\n",
        "1100,up,43,\",\",78\n",
        "1200,down,0,a,79\n",
        "1300,down,122,,80\n",  # F1, outside the classes
        "kt-keytap: tap disabled\n",
        "1400,sideways,0,a\n",
    ]
    ev = keys.parse_lines(lines)
    assert len(ev) == 4
    assert ev["t_ns"].tolist() == [1000, 1100, 1200, 1300]
    downs = keys.keydowns(ev)
    assert [keys.CLASSES[i] for i in downs["label"]] == [",", "a"]
    assert ev["label"][3] == -1


def test_load_csv(tmp_path):
    p = tmp_path / "keys.csv"
    p.write_text("5,down,49, ,9\n6,up,49, ,10\n")
    ev = keys.load_csv(p)
    np.testing.assert_array_equal(ev["down"], [True, False])
    assert keys.CLASSES[ev["label"][0]] == " "


def test_autorepeat_keydowns_are_dropped():
    lines = [
        "1000,down,51,,1,0",   # physical backspace
        "2000,down,51,,2,1",   # held: OS auto-repeat
        "3000,down,51,,3,1",
        "4000,up,51,,4,0",
        "5000,down,0,a,5",     # old 5-column format still parses
    ]
    ev = keys.parse_lines(lines)
    downs = keys.keydowns(ev)
    assert list(downs["t_ns"]) == [1000, 5000]
