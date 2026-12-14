import curses

import numpy as np
import pytest

import synth
from keytremor import dataset, features, keys, live, models


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("live")
    text = "the quick brown fox jumps over the lazy dog. " * 6
    train_s = dataset.load_session(synth.write_typing_session(root, "t", "a", "desk", text, seed=1))
    test_s = dataset.load_session(synth.write_typing_session(root, "t", "b", "desk", text, seed=2,
                                                             typo_rate=0.0))
    w = features.from_session(train_s)
    return models.make("knn").fit(w.x, w.y), test_s


def stream(dec, rec, chunk=80):
    for i in range(0, len(rec), chunk):
        dec.push(rec[i:i + chunk])
        dec.step()


def test_live_finds_and_classifies_keystrokes(trained):
    model, sess = trained
    dec = live.LiveDecoder(model)
    stream(dec, sess.imu)
    truth = keys.keydowns(sess.keys)["t_ns"].astype(np.int64)
    found = np.array(dec.t_ns)
    assert abs(len(found) - len(truth)) <= 0.1 * len(truth)
    near = np.abs(found[:, None] - truth[None, :]).min(axis=1)
    assert np.median(near) < 15e6
    top = np.array(dec.probas).argmax(axis=1)
    assert (top == keys.CLASS_INDEX[" "]).sum() > 10


def test_text_raw_and_lm_have_same_shape(trained):
    model, sess = trained
    dec = live.LiveDecoder(model)
    stream(dec, sess.imu[: len(sess.imu) // 2], chunk=400)
    raw, dec_lm = dec.text(False), dec.text(True)
    assert [len(x) for x in raw] == [len(x) for x in dec_lm]
    assert dec.text(True) == dec_lm  # cached finished lines are stable


def test_truth_lines_replays_edits():
    ev = synth.typing_events("ab", np.random.default_rng(0))[0]
    extra = np.array([(ev["t_ns"][-1] + 10**8, True, 51, keys.class_index(51))], dtype=keys.EVENT_DTYPE)
    assert live.truth_lines(ev) == ["ab", ""]
    assert live.truth_lines(np.concatenate([ev[:2], extra])) == [""]


def test_wrap_and_shade():
    rows = live.wrap([[("a", 0.9)] * 5, [], [("b", 0.1)] * 2], width=2, height=3)
    assert ["".join(c for c, _ in r) for r in rows] == ["a", "", "bb"]
    assert live.shade(0.9) == curses.A_BOLD and live.shade(0.1) == curses.A_DIM


def test_imports_without_curses(monkeypatch):
    """Windows Python has no curses: `keytremor eval` (cli imports every subcommand) must still work."""
    import importlib
    import sys

    from keytremor import live

    monkeypatch.setitem(sys.modules, "curses", None)
    try:
        assert importlib.reload(live).curses is None
    finally:
        monkeypatch.undo()
        importlib.reload(live)
