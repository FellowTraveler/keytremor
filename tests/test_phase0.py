import json

import numpy as np
import pytest

import synth
from keytremor import phase0, sweep


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    s = synth.write_phase0_sessions(tmp_path_factory.mktemp("p0"))
    return phase0.analyze(s["rest"], s["sweep"], s["typing"], s["isolated"], s["nosudo"])


def test_timing_and_noise(result):
    assert result["synthetic"] is True
    assert 790 < result["timing"]["rate_hz"] < 810
    assert all(0.0005 < v < 0.002 for v in result["noise_floor"]["std_g"].values())
    assert result["sudo"] == {"checked": True, "unprivileged_samples": 1600, "sudo_required": False}


def test_crosstalk_finds_aliased_tones(result):
    c = result["crosstalk"]
    assert c["steps_ok"] == len(c["steps"]) == 12
    low = c["steps"][0]
    assert low["f_hz"] == 100.0 and abs(low["peak_imu_hz"] - 100) <= 13
    assert low["max_excess_db"] > 15
    assert c["overlap_bands"] and all(b["lo_hz"] >= 20 for b in c["overlap_bands"])
    json.dumps(result)  # JSON-serializable


def test_detection_and_knn_beat_chance(result):
    assert result["detection"]["f1"] > 0.9
    k = result["knn"]
    assert k["per_key"]["top1"] > 3 * k["per_key"]["chance"]
    assert k["hand"]["acc"] > k["hand"]["chance"] + 0.2
    assert result["keystroke_energy"]["snr_db_median"] > 10


def test_typing_errors_are_counted_and_backspace_is_seen(result):
    e = result["typing_errors"]
    assert e["by_status"]["fixed"] > 0
    assert e["by_status"]["backspace"] == e["by_status"]["fixed"]
    assert e["by_status"]["typo"] == 0
    bs = result["knn"]["backspace"]
    assert bs["n"] == e["by_status"]["backspace"] and bs["recall"] > 0.5
    assert {"ok", "fixed", "backspace"} <= set(result["knn"]["by_status"])


def test_bands_runs():
    assert phase0.bands(np.array([0, 1, 1, 0, 1], bool)) == [(1, 2), (4, 4)]


def test_sweep_uses_driver_and_writes_rows(tmp_path):
    played = []

    class FakeDriver:
        def __init__(self, note=""):
            self.replies = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def play(self, tones):
            played.append(tones)
            self.replies.append({"ok": True, "t_ns": 123 + len(played), "d_ms": tones[0].d_ms})
            return True

    rows = sweep.run(tmp_path / "sweep.csv", steps=5, driver_factory=FakeDriver, sleep=lambda s: None)
    assert len(played) == 5 and played[0][0].f == 100.0 and played[-1][0].f == 4000.0
    assert sweep.load(tmp_path / "sweep.csv") == rows
    assert sweep.TONE_MS <= sweep.GAP_MS  # keeps duty under 50% before the governor


def test_pipeline_end_to_end_synthetic(tmp_path):
    import phase0_synth

    md = phase0_synth.main(tmp_path / "results" / "phase0.json", tmp_path / "reports")
    text = md.read_text()
    assert "SYNTHETIC DATA" in text
    for name in ("spectrogram", "crosstalk", "spectra"):
        assert (tmp_path / "reports" / "img" / f"phase0_{name}.png").stat().st_size > 1000


def test_detection_cv_picks_and_curve(result):
    d = result["detection"]
    assert len(d["picks"]) == phase0.FOLDS
    assert len(d["curve"]) == len(phase0.DETECT_K) * len(phase0.DETECT_REFRACTORY_MS)
    assert result["knn"]["linear"]["balanced"] > result["knn"]["per_key"]["uniform_chance"]


def test_gate_rules():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "report_phase0", Path(__file__).parent.parent / "scripts" / "report_phase0.py")
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    band = {"key_excess_db": 23.0, "motor_excess_db": 7.0}
    assert rp.crosstalk_level({"overlap_bands": []}) == "no"
    assert rp.crosstalk_level({"overlap_bands": [band]}) == "partial"
    assert rp.crosstalk_level({"overlap_bands": [{**band, "motor_excess_db": 21.0}]}) == "yes"
