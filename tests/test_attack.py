import json

import numpy as np
import pytest

import synth
from keytremor import dataset, eval as ev, features, keys, models, train

FAST = {"cnn": {"epochs": 15, "device": "cpu"}}


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    root = tmp_path_factory.mktemp("atk")
    synth.write_attack_sessions(root)
    return train.typing_sessions(root)


@pytest.fixture(scope="module")
def result(sessions):
    return ev.evaluate(sessions, model_kw=FAST, decode=None, select=False)


def test_windows_have_fixed_length_and_metadata(sessions):
    w = features.from_session(sessions[0])
    assert w.x.shape[1:] == (features.window_len(), 3)
    assert len(w) == len(w.status) == len(w.session) > features.MIN_KEYS
    assert set(w.status) <= set(("ok", "fixed", "backspace", "enter", "erased", "typo"))
    assert (w.status == "backspace").sum() == (w.y == keys.CLASS_INDEX[keys.BACKSPACE]).sum()


def test_typing_sessions_skip_short_and_shielded(tmp_path):
    synth.write_typing_session(tmp_path, "t1", "a", "desk", "the quick brown fox " * 4, seed=1)
    synth.write_synth_session(tmp_path, "t1", "short", text="hi")
    d = synth.write_typing_session(tmp_path, "t1", "b", "desk", "the quick brown fox " * 4, seed=2)
    meta = json.loads((d / dataset.META_FILE).read_text())
    dataset.write_meta(d, {**meta, "shield": "noise"})
    assert [s.path.name for s in train.typing_sessions(tmp_path)] == ["a"]


def test_session_folds_never_share_a_session(sessions):
    w = features.load(sessions)
    scheme, folds = train.session_folds(w)
    assert scheme == "leave-one-session-out" and len(folds) == 5
    for _, tr, te in folds:
        assert not set(w.session[tr]) & set(w.session[te])
        assert set(w.typist[tr]) == set(w.typist[te])  # same typist
    cross = train.typist_folds(w)
    assert [c[0] for c in cross] == ["t1", "t2"]
    assert all(not set(w.typist[tr]) & set(w.typist[te]) for _, tr, te in cross)


def test_single_session_falls_back_to_time_blocks(sessions):
    w = features.load(sessions[:1])
    scheme, folds = train.session_folds(w)
    assert scheme == "blocked-within-session" and len(folds) == train.BLOCKS
    for _, tr, te in folds:
        assert not set(tr) & set(te)
        lo, hi = w.t_ns[te].min(), w.t_ns[te].max()
        assert not ((w.t_ns[tr] >= lo) & (w.t_ns[tr] <= hi)).any()  # one contiguous block


def test_prefix_keeps_every_session(sessions):
    w = features.load(sessions)
    idx = np.arange(len(w))
    p = train.prefix(w, idx, 0.1)
    assert set(w.session[p]) == set(w.session)
    assert len(p) < 0.15 * len(w)


def test_apply_keys_and_words():
    i = keys.CLASS_INDEX
    seq = [i["h"], i["x"], i[keys.BACKSPACE], i["i"], i[" "], i["y"], i["o"], i[keys.ENTER]]
    assert ev.apply_keys(seq) == "hi yo"
    assert ev.line_spans(np.array(seq + [i["a"]])) == [(0, 8), (8, 9)]
    assert ev.word_hits("the cat sat", "the bat sat") == (2, 3)


def test_models_beat_chance_and_roundtrip(sessions, tmp_path):
    w = features.load(sessions)
    for name, kw in (("knn", {}), ("cnn", FAST["cnn"])):
        m = train.fit(name, w, **kw)
        p = m.predict_proba(w.x[:20])
        assert p.shape == (20, len(keys.CLASSES)) and np.allclose(p.sum(axis=1), 1)
        path = tmp_path / f"m.{train.EXT[name]}"
        m.save(path)
        assert np.allclose(models.load(name, path).predict_proba(w.x[:20]), p, atol=1e-5)


def test_eval_result(result):
    assert result["synthetic"] and result["scheme"] == "leave-one-session-out"
    assert result["typists"] == ["t1", "t2"] and result["surfaces"] == ["desk", "lap"]
    assert result["detection"]["overall"]["f1"] > 0.9
    assert result["lm_available"] is False
    for name in ("knn", "cnn"):
        m = result["models"][name]
        k = m["same_typist"]["overall"]
        assert k["balanced"] > 3 * k["uniform_chance"]
        assert k["top3"] >= k["top1"]
        assert set(m["same_typist"]["by_surface"]) == {"desk", "lap"}
        assert {"ok", "fixed", "backspace"} <= set(m["same_typist"]["by_status"])
        assert m["same_typist"]["backspace"]["n"] > 0
        assert m["same_typist"]["words"]["raw"] is not None and m["same_typist"]["words"]["lm"] is None
        assert m["cross_typist"]["overall"]["n"] == k["n"]
        assert [p["fraction"] for p in m["learning_curve"]] == list(ev.FRACTIONS)
        n = [p["train_keystrokes"] for p in m["learning_curve"]]
        assert n == sorted(n)
        assert m["plateau"]["verdict"] in ("levelled off", "more data still helps")
    json.dumps(result)


def test_lm_decoder_is_used_when_given(sessions):
    r = ev.evaluate(sessions[:2], models=("knn",), fractions=(1.0,), decode=lambda p: "the", select=False)
    words = r["models"]["knn"]["same_typist"]["words"]
    assert r["lm_available"] and words["lm"] is not None and 0 <= words["cer_lm"] and 0 <= words["cer"]
    assert "lm_chars" not in words  # only the shipped LM gets the character-beam comparison row


def test_report(result, tmp_path):
    import report_attack

    res = tmp_path / "attack.json"
    res.write_text(json.dumps(result))
    md = report_attack.main(res, tmp_path).read_text()
    assert "SYNTHETIC DATA" in md and "leave-one-session-out" in md
    assert "levelled off" in md or "more data still helps" in md
    assert (tmp_path / "img" / "attack_learning_curve.png").stat().st_size > 1000
    assert "## Limitations" in md


def test_limitations_flags_thin_surface():
    import report_attack

    r = {"typists": ["a"], "sessions": [{"surface": "desk"}] * 3 + [{"surface": "lap"}]}
    text = "\n".join(report_attack.limitations(r))
    assert "lap: only 1 session**" in text and "desk" not in text.split("lap")[0]
    assert "One typist" in text


def test_cli_train_writes_model(sessions, tmp_path):
    from keytremor import cli

    root = sessions[0].path.parents[2]
    out = tmp_path / "knn.pkl"
    assert cli.main(["train", "--model", "knn", "--root", str(root), "--surface", "lap", "--out", str(out)]) == 0
    assert out.stat().st_size > 0
