"""Lot X2: feature specs, new models, nested (honest) selection."""

import os
from dataclasses import replace

import numpy as np
import pytest
import torch

import synth
from keytremor import eval as ev, features, jobs, keys, models
from keytremor import select as sel
from keytremor import train
from keytremor.models import cnn, gbm, nets

TINY = {"epochs": 3, "device": "cpu"}


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    root = tmp_path_factory.mktemp("sel")
    synth.write_attack_sessions(root, chars=150)
    return train.typing_sessions(root, typist="t1")


def with_gyro(sess):
    g = sess.imu.copy()
    g["x"], g["y"], g["z"] = g["y"], g["z"], g["x"]
    return replace(sess, gyro=g)


def test_spec_channels_and_length(sessions):
    s = sessions[0]
    base = features.from_session(s)
    assert base.x.shape[1:] == (features.window_len(), 3)
    long = features.Spec(pre_ms=30.0, post_ms=170.0)
    assert features.from_session(s, spec=long).x.shape[1] == features.window_len(long) == 160
    ctx = features.from_session(s, spec=features.Spec(context=True))
    assert ctx.x.shape[2] == 9
    assert np.allclose(ctx.x[1:, :, :3], base.x[:-1]) or (ctx.x[1:, :, :3] == 0).any()
    assert np.allclose(ctx.x[:, :, 3:6], base.x)
    gy = features.from_session(with_gyro(s), spec=features.Spec(gyro=True))
    assert gy.x.shape[2] == 6 and np.abs(gy.x[:, :, 3:]).max() > 0
    assert features.from_session(s, spec=features.Spec(gyro=True)).x.shape[2] == 3  # no gyro.bin
    norm = features.from_session(s, spec=features.Spec(norm="session"))
    assert norm.x.std() > 10 * base.x.std()


def test_onset_alignment_finds_the_transient():
    rate = 800.0
    t = np.arange(1600) / rate
    hp = np.zeros((1600, 3))
    hp[800:840, 0] = np.sin(np.arange(40))  # onset at 1.0 s
    got = features.onsets(hp, t, rate, np.array([1.01, 1.5]))
    assert abs(got[0] - 1.0) < 0.004
    assert got[1] == pytest.approx(1.5)  # nothing in range: stays put


def test_common_keeps_shared_keystrokes(sessions):
    ws = features.common({features.DEFAULT: features.load(sessions),
                          "long": features.load(sessions, spec=features.Spec(pre_ms=1100.0))})
    a, b = ws.values()
    assert len(a) == len(b) and (a.t_ns == b.t_ns).all() and (a.session == b.session).all()
    assert len(a) < len(features.load(sessions))  # the long window drops the first keys


@pytest.mark.parametrize("arch,cin", [("cnn", 3), ("rescnn", 6), ("inception", 3), ("ctx", 9)])
def test_nets_output_shape(arch, cin):
    out = nets.build(arch, cin)(torch.zeros(4, cin, 104))
    assert out.shape == (4, len(keys.CLASSES))


def test_cnn_ensemble_roundtrip_and_old_format(sessions, tmp_path):
    w = features.load(sessions)
    m = cnn.CNN(arch="inception", aug=True, seeds=2, **TINY).fit(w.x, w.y)
    assert len(m.nets) == 2
    p = m.predict_proba(w.x[:10])
    assert np.allclose(p.sum(axis=1), 1)
    m.save(tmp_path / "m.pt")
    assert np.allclose(cnn.CNN.load(tmp_path / "m.pt", device="cpu").predict_proba(w.x[:10]), p, atol=1e-5)
    old = cnn.CNN(**TINY).fit(w.x, w.y)
    torch.save({"state": old.model.state_dict(), "scale": old.scale, "epochs": 3}, tmp_path / "old.pt")
    assert np.allclose(cnn.CNN.load(tmp_path / "old.pt", device="cpu").predict_proba(w.x[:5]),
                       old.predict_proba(w.x[:5]), atol=1e-5)


def test_warp_keeps_length():
    x = torch.randn(2, 3, 104)
    assert cnn.warp(x, 0.9).shape == x.shape == cnn.warp(x, 1.1).shape


def test_gbm(sessions, tmp_path):
    w = features.load(sessions)
    m = models.make("gbm", max_iter=5).fit(w.x, w.y)
    p = m.predict_proba(w.x[:7])
    assert p.shape == (7, len(keys.CLASSES)) and np.allclose(p.sum(axis=1), 1)
    m.save(tmp_path / "g.pkl")
    assert np.allclose(models.load("gbm", tmp_path / "g.pkl").predict_proba(w.x[:7]), p)
    assert gbm.spectrogram_features(w.x[:2]).shape[0] == 2


def test_inner_folds_are_session_disjoint_inside_train(sessions):
    w = features.load(sessions)
    _, folds = train.session_folds(w)
    for _, tr, te in folds:
        inner = sel.inner_folds(w, tr)
        assert len(inner) == sel.INNER_K
        for itr, ite in inner:
            assert set(itr) | set(ite) <= set(tr) and not set(ite) & set(te)
            assert not set(w.session[itr]) & set(w.session[ite])


def small_cands():
    c = sel.candidates()
    return {n: c[n] for n in (sel.BASELINE, "gbm", "ctx+aug")}


def test_selection_never_sees_the_test_session(sessions, monkeypatch):
    cands = sel.with_overrides(small_cands(), {"cnn": TINY, "gbm": {"max_iter": 3}})
    ws = sel.windows(sessions, cands)
    _, folds = train.session_folds(ws[features.DEFAULT])
    seen = []
    real = sel.run_task
    monkeypatch.setattr(sel, "run_task", lambda t, w: (seen.append(t), real(t, w))[1])
    for _, tr, te in folds:
        seen.clear()
        sel.choose(ws, cands, tr)
        assert seen and all(not set(t[3]) & set(te) and not set(t[4]) & set(te) for t in seen)


def test_evaluate_with_selection(sessions):
    r = ev.evaluate(sessions, models=("knn", "cnn"), fractions=(0.5, 1.0), decode=None,
                    model_kw={"cnn": TINY, "gbm": {"max_iter": 3}}, candidates=small_cands(), log=lambda *_: None)
    s = r["selection"]
    assert [f["chosen"] in s["candidates"] for f in s["folds"]] == [True] * len(r["folds"])
    rows = {row["name"]: row for row in s["comparison"]}
    assert rows[sel.BASELINE]["delta_balanced_pp"] == 0
    assert {"nested (single seed)", "nested + ensemble", "gbm", "ctx+aug"} <= set(rows)
    n = r["models"]["nested"]
    assert n["same_typist"]["overall"]["n"] == r["models"]["cnn"]["same_typist"]["overall"]["n"]
    assert [p["fraction"] for p in n["learning_curve"]] == [0.5, 1.0]
    # the baseline CNN entry reuses the candidate's outer-fold probabilities
    assert r["models"]["cnn"]["learning_curve"][-1]["balanced"] == pytest.approx(rows[sel.BASELINE]["balanced"])
    assert r["gyro"] is False and "cnn+aug+gyro" not in s["candidates"]


def test_gyro_candidates_only_with_gyro():
    assert "inception+aug+gyro" in sel.candidates(gyro=True)
    assert not any("gyro" in n for n in sel.candidates(gyro=False))


def test_runner_parallel_matches_inline(sessions):
    """KT_JOBS>1 (spawned workers) gives the same probabilities as inline, in task order."""
    cands = sel.with_overrides(small_cands(), {"cnn": TINY, "gbm": {"max_iter": 3}})
    ws = sel.windows(sessions, cands)
    _, folds = train.session_folds(ws[features.DEFAULT])
    tasks = [sel.task(c, tr, te) for c in cands.values() for _, tr, te in folds]
    inline = sel.run_all(tasks, ws)
    with jobs.Runner(ws, jobs=2) as r:
        par = sel.run_all(tasks, ws, r)
    assert len(par) == len(inline)
    for a, b in zip(inline, par):
        assert np.allclose(a, b, atol=1e-5)


def test_n_jobs_env(monkeypatch):
    monkeypatch.setenv("KT_JOBS", "1")
    assert jobs.n_jobs() == 1
    monkeypatch.setenv("KT_JOBS", "100000")
    assert jobs.n_jobs() == os.cpu_count()
    monkeypatch.setenv("KT_JOBS", "x")
    assert jobs.n_jobs() == os.cpu_count()


def test_window_cache_roundtrip(sessions, tmp_path, monkeypatch):
    monkeypatch.setenv("KT_CACHE", str(tmp_path))
    spec = features.Spec(align="onset")
    a = features.load(sessions, spec=spec, cache=True)
    assert len(list((tmp_path / "windows").iterdir())) == 1
    b = features.load(sessions, spec=spec, cache=True)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y) and list(a.session) == list(b.session)
    assert b.session.dtype == object
    features.load(sessions[:1], spec=spec, cache=True)
    assert len(list((tmp_path / "windows").iterdir())) == 2  # other data, other key


def test_share_writes_mmappable_arrays(sessions, tmp_path):
    w = features.load(sessions)
    paths = jobs.share({features.DEFAULT: w}, tmp_path)
    x, y = paths[features.DEFAULT]
    assert np.array_equal(np.load(x, mmap_mode="r"), w.x) and np.array_equal(np.load(y), w.y)
    assert jobs.share({features.DEFAULT: w}, tmp_path) == paths
