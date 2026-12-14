import json

from keytremor import edits

CODE = {"t": 17, "h": 4, "e": 14, "w": 13, "x": 7, " ": 49, "a": 0}
BS, ENTER, LEFT = 51, 36, 123


def write(tmp_path, seq, prompts=None):
    """seq: list of chars, or ('bs', rep) / 'enter' / 'left'. Writes keys.csv (+ prompts.jsonl)."""
    rows, t = [], 1000
    for k in seq:
        rep = 0
        if isinstance(k, tuple):
            k, rep = k
        code = {"bs": BS, "enter": ENTER, "left": LEFT}.get(k, CODE.get(k))
        char = k if len(k) == 1 else ""
        rows.append(f"{t},down,{code},{char},{t},{rep}")
        rows.append(f"{t + 50},up,{code},,{t + 50},0")
        t += 100
    (tmp_path / "keys.csv").write_text("\n".join(rows) + "\n")
    if prompts:
        lines = [json.dumps({"prompt": p, "typed": ty, "t_shown_ns": 0, "t_done_ns": 10**9})
                 for p, ty in prompts]
        (tmp_path / edits.PROMPTS_FILE).write_text("\n".join(lines) + "\n")
    return tmp_path


def statuses(d):
    downs, lines = edits.annotate(d)
    return [k.status for k in downs], lines


def test_corrected_typo(tmp_path):
    # prompt "the": typed t h w ⌫ e ⏎
    d = write(tmp_path, ["t", "h", "w", ("bs", 0), "e", "enter"], [("the", "the")])
    st, lines = statuses(d)
    assert st == ["ok", "ok", "fixed", "backspace", "ok", "enter"]
    assert lines[0].reliable


def test_uncorrected_typo(tmp_path):
    d = write(tmp_path, ["t", "h", "w", "enter"], [("the", "thw")])
    st, _ = statuses(d)
    assert st == ["ok", "ok", "typo", "enter"]


def test_right_letter_erased_is_not_a_mistake(tmp_path):
    # typed "thx", erased x and h, retyped "he"
    d = write(tmp_path, ["t", "h", "x", ("bs", 0), ("bs", 0), "h", "e", "enter"], [("the", "the")])
    st, _ = statuses(d)
    assert st[:5] == ["ok", "erased", "fixed", "backspace", "backspace"]


def test_held_backspace_erases_but_is_not_a_keystroke(tmp_path):
    d = write(tmp_path, ["t", "x", "x", ("bs", 0), ("bs", 1), "h", "e", "enter"], [("the", "the")])
    downs, lines = edits.annotate(d)
    s = edits.summary(downs, lines)
    assert s["keystrokes"] == 7 and s["auto_repeats"] == 1
    assert s["by_status"]["fixed"] == 2 and s["by_status"]["backspace"] == 1
    assert lines[0].replayed == "the"


def test_arrow_keys_mark_line_unreliable(tmp_path):
    d = write(tmp_path, ["t", "e", "left", "h", "enter"], [("the", "the")])
    _, lines = statuses(d)
    assert not lines[0].reliable


def test_mismatch_with_typed_text_marks_unreliable(tmp_path):
    # Option+Backspace (word delete) is invisible to the replay
    d = write(tmp_path, ["t", "h", "e", "enter"], [("the", "")])
    _, lines = statuses(d)
    assert not lines[0].reliable


def test_without_prompts_splits_on_enter(tmp_path):
    d = write(tmp_path, ["a", "w", ("bs", 0), "enter", "t", "enter"])
    st, lines = statuses(d)
    assert len(lines) == 2 and st[1] == "fixed" and lines[1].replayed == "t"


def test_write_session_writes_csv(tmp_path):
    d = write(tmp_path, ["t", "h", "w", ("bs", 0), "e", "enter"], [("the", "the")])
    s = edits.write_session(d)
    rows = (d / edits.EDITS_FILE).read_text().splitlines()
    assert rows[0].startswith("t_ns,keycode,char,label,status")
    assert len(rows) == 7 and s["error_rate"] == round(1 / 4, 4)
