"""Lot X4: gyro ablation and paper-style (within-session) score."""

from dataclasses import replace

import numpy as np
import pytest

import synth
from keytremor import ablation as ab, features, train

TINY = {"cnn": {"epochs": 2, "device": "cpu"}}


def with_gyro(sess):
    g = sess.imu.copy()
    g["x"], g["y"], g["z"] = g["y"], g["z"], g["x"]
    return replace(sess, gyro=g)


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    root = tmp_path_factory.mktemp("abl")
    synth.write_attack_sessions(root, chars=150)
    ss = train.typing_sessions(root, typist="t1")
    return [with_gyro(s) if i else s for i, s in enumerate(ss)]  # first one has no gyro


@pytest.fixture(scope="module")
def result(sessions):
    return ab.run(sessions, seeds=2, model_kw=TINY, decode=None, log=lambda *_: None)


def test_stratified_folds_test_every_keystroke_once(sessions):
    w = features.load(sessions)
    folds = ab.stratified_folds(w, k=3)
    tested = np.concatenate([te for _, _, te in folds])
    assert sorted(tested) == list(range(len(w)))
    for _, tr, te in folds:
        assert not set(tr) & set(te)
        assert set(w.session[te]) <= set(w.session[tr])  # within-session: same sessions on both sides


def test_gyro_ablation_same_keystrokes_and_sessions(result, sessions):
    g = result["gyro_ablation"]
    a, b = g["arms"]["accel"], g["arms"]["accel+gyro"]
    assert a["channels"] == 3 and b["channels"] == 6
    assert a["sessions"] == b["sessions"] == [s.id for s in sessions[1:]]
    assert a["report"]["overall"]["n"] == b["report"]["overall"]["n"] == a["keystrokes"]
    assert "confusion" not in a["report"]


def test_paper_style_setups(result, sessions):
    p = result["paper_style"]
    assert set(p["setups"]) == {"all sessions, accel", "gyro sessions, accel", "gyro sessions, accel+gyro"}
    full = p["setups"]["all sessions, accel"]
    assert full["sessions"] == [s.id for s in sessions] and full["folds"] == ab.K
    assert full["report"]["overall"]["n"] == full["keystrokes"]
    assert result["model"] == ab.MODEL and result["seeds"] == 2


def test_cli_lists_ablation():
    from keytremor import cli

    assert "ablation" in cli.COMMANDS and "ablation" in cli.WITH_ARGS


def test_report_sections(result):
    import report_attack_extra as rx

    gyro, paper = "\n".join(rx.gyro_section(result)), "\n".join(rx.paper_section(result))
    assert "accel+gyro" in gyro and "points" in gyro
    assert "Paper-style (easier: same session seen in training)" in paper
    assert "Not run" in rx.gyro_section(None)[0]
