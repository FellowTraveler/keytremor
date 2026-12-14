import json

import numpy as np

import synth
from keytremor import corpus, dataset, imu, keys


def test_synth_session_round_trips(tmp_path):
    rec, events = synth.make_session(seed=1)
    meta = {"typist": "t1", "surface": "desk", "shield": "none", "corpus": "v1"}
    d = dataset.write_session(dataset.session_dir("t1", "s1", root=tmp_path), rec, events, meta)
    assert d == tmp_path / dataset.VERSION / "t1" / "s1"
    s = dataset.load_session(d)
    assert np.array_equal(s.imu, rec)
    assert np.array_equal(s.keys, events)
    assert s.meta == {**meta, "layout": "us"}  # detected for sessions without one
    assert s.id == "t1/s1"
    assert s.gyro is None  # old (accel-only) sessions still load


def test_gyro_round_trips(tmp_path):
    rec, events = synth.make_session(seed=4)
    d = dataset.write_session(tmp_path / "s", rec, events, {}, gyro=rec[::2])
    assert np.array_equal(dataset.load_session(d).gyro, rec[::2])


def test_synth_has_transients_at_keydowns():
    rec, events = synth.make_session(seed=2)
    g = imu.to_g(rec)
    rate = imu.sample_rate(rec)
    assert 790 < rate < 810
    energy = np.linalg.norm(g - g.mean(axis=0), axis=1)
    t = (rec["t_ns"].astype(np.int64) - int(rec["t_ns"][0])) / 1e9
    down_t = (keys.keydowns(events)["t_ns"].astype(np.int64) - int(rec["t_ns"][0])) / 1e9
    near = np.zeros(len(t), bool)
    for dt in down_t:
        near |= (t >= dt) & (t < dt + 0.03)
    assert energy[near].mean() > 5 * energy[~near].mean()


def test_find_sessions_filters_by_meta(tmp_path):
    synth.write_synth_session(tmp_path, session_id="a", surface="desk")
    synth.write_synth_session(tmp_path, session_id="b", surface="lap")
    assert [p.name for p in dataset.find_sessions(tmp_path)] == ["a", "b"]
    assert [p.name for p in dataset.find_sessions(tmp_path, surface="lap")] == ["b"]
    sessions = dataset.load_all(tmp_path, surface="desk")
    assert len(sessions) == 1 and sessions[0].meta["synthetic"] is True
    meta = json.loads((sessions[0].path / dataset.META_FILE).read_text())
    assert meta["dataset_version"] == dataset.VERSION


def test_corpus_v1_covers_all_typed_classes():
    text = corpus.load()
    assert 2500 < len(text) < 4000
    assert set(text) == corpus.ALLOWED
    lines = corpus.prompts(text)
    assert all(len(line) <= 60 for line in lines)
    assert " ".join(lines) == text


def test_normalize_folds_punctuation():
    assert corpus.normalize("Hello;  World!\nIt's  a-ok?") == "hello, world. its a ok."
