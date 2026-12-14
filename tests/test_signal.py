import numpy as np

import synth
from keytremor import keys
from keytremor import signal as ks


def test_highpass_removes_gravity():
    rate = 800.0
    t = np.arange(4000) / rate
    g = np.zeros((4000, 3))
    g[:, 2] = -1.0
    g[:, 0] = 0.01 * np.sin(2 * np.pi * 100 * t)
    hp = ks.highpass(g, rate)
    assert abs(hp[200:-200, 2]).max() < 1e-3
    assert 0.006 < hp[200:-200, 0].std() < 0.008


def test_match_events_and_prf():
    tp, off = ks.match_events(np.array([1.01, 2.0, 5.0]), np.array([1.0, 2.0, 3.0]))
    assert tp == 2 and np.allclose(sorted(off), [0.0, 0.01])
    m = ks.prf(tp, 3, 3)
    assert np.isclose(m["precision"], 2 / 3) and np.isclose(m["recall"], 2 / 3)
    assert ks.prf(0, 0, 0)["f1"] == 0.0


def test_detect_onsets_on_synth():
    rec, events = synth.make_session(seed=4)
    t, g, rate = ks.resample_uniform(rec)
    found = t[ks.detect_onsets(g, rate)]
    truth = (keys.keydowns(events)["t_ns"].astype(np.int64) - int(rec["t_ns"][0])) / 1e9
    tp, _ = ks.match_events(found, truth)
    m = ks.prf(tp, len(found), len(truth))
    assert m["recall"] > 0.9 and m["precision"] > 0.9


def test_windows_drop_edges():
    g = np.zeros((1000, 3))
    w, keep = ks.windows(g, 800.0, np.array([0.0, 0.5, 1.24]), 20, 110)
    assert keep.tolist() == [False, True, False]
    assert w.shape == (1, 16 + 88, 3)


def test_psd_peak_at_tone():
    rate = 800.0
    t = np.arange(8000) / rate
    g = np.stack([np.sin(2 * np.pi * 125 * t), np.zeros_like(t), np.zeros_like(t)], axis=1)
    f, p = ks.psd(g, rate, 64)
    assert f[p.argmax()] == 125.0
