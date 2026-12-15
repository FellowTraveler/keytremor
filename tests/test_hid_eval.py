"""HID-timing evaluation helpers (keytremor/hid_eval.py): onset perturbation, onset vs tap
metrics, and the timing-jitter effect on classification (synthetic session)."""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

import synth
from keytremor import endtoend as e2e, features, hid_eval, keys, phase0
from keytremor import dataset


def test_perturb_perfect_source_matches_truth():
    true_s = np.arange(0, 2, 0.1)
    out = hid_eval.perturb_onsets(true_s, jitter_ms=0, miss_rate=0, false_rate=0)
    assert np.allclose(out["onset_s"], true_s) and out["kept"].all() and out["n_false"] == 0
    m = hid_eval.onset_metrics(out["onset_s"], true_s)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert abs(m["timing_error_ms_p25_p50_p75"][1]) < 1e-6  # zero median timing error


def test_perturb_misses_lower_recall():
    true_s = np.arange(0, 5, 0.1)
    out = hid_eval.perturb_onsets(true_s, miss_rate=0.3, rng=np.random.default_rng(1))
    m = hid_eval.onset_metrics(out["onset_s"], true_s)
    assert 0.55 < m["recall"] < 0.85  # ~70% kept
    assert m["precision"] > 0.95  # no spurious onsets


def test_perturb_false_onsets_lower_precision():
    true_s = np.arange(0, 5, 0.1)
    out = hid_eval.perturb_onsets(true_s, false_rate=0.5, rng=np.random.default_rng(2))
    assert out["n_false"] == 25
    m = hid_eval.onset_metrics(out["onset_s"], true_s)
    assert m["recall"] > 0.95 and m["precision"] < 0.85


def test_jitter_shows_up_as_timing_error():
    true_s = np.arange(0, 5, 0.1)
    out = hid_eval.perturb_onsets(true_s, jitter_ms=10, rng=np.random.default_rng(3))
    m = hid_eval.onset_metrics(out["onset_s"], true_s, tol_s=0.05)
    assert 5 < m["timing_error_ms_mean_abs"] < 15  # ~8 ms mean |error| for 10 ms std


@pytest.fixture(scope="module")
def synth_sig():
    """A synthetic session + a kNN trained on true-key-down windows, for the jitter test."""
    text = " ".join(["the quick brown fox jumps over the lazy dog."] * 6)
    rec, events = synth.make_session(text=text, seed=5)
    sess = dataset.Session(".", rec, events, {"layout": "us"}, None)
    sig = e2e.session_signal(sess, features.DEFAULT)
    true_s = phase0.keydown_times(sess)
    labels = keys.keydowns(sess.keys)["label"].astype(int)
    x, keep = e2e.cut(sig, true_s, features.DEFAULT)
    clf = KNeighborsClassifier(5).fit(x[keep].reshape(len(x[keep]), -1), labels[keep])
    predict = lambda w: clf.predict(w.reshape(len(w), -1))
    return sig, true_s, labels, predict


def test_timing_jitter_degrades_classification(synth_sig):
    sig, true_s, labels, predict = synth_sig
    exact = hid_eval.onset_label_accuracy(sig, features.DEFAULT, predict, true_s, labels, true_s)
    jit = hid_eval.perturb_onsets(true_s, jitter_ms=40, rng=np.random.default_rng(9))["onset_s"]
    noisy = hid_eval.onset_label_accuracy(sig, features.DEFAULT, predict, true_s, labels, jit)
    assert exact["top1"] > 0.8  # perfect timing on these distinct synthetic rings
    assert noisy["matched"] > 0
    assert noisy["top1"] < exact["top1"]  # jitter costs accuracy, as the real data shows (~12 pts)
