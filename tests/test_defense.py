import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import synth_shield
from keytremor import attack_filters, costs, dataset, defense_eval as de, features, keys, train

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    r = tmp_path_factory.mktemp("def")
    synth_shield.write_defense_sessions(r, modes=("noise", "decoy"))
    return r


@pytest.fixture(scope="module")
def result(root):
    return de.evaluate(root, models=("knn",), modes=("noise", "decoy", "sync"), decode=None)


# ---- verdict rule ----------------------------------------------------------------------------

def agg(top1, chance=0.15, lm=None, std=0.01):
    rows = [{"n": 100, "top1": top1 + d, "balanced": top1, "chance": chance, "uniform_chance": 0.04,
             "words_raw": 0.0, "words_lm": lm} for d in (-std, std)]
    return de.aggregate(rows)


def test_blocks_needs_both_conditions():
    base = agg(0.8)
    assert de.verdict(agg(0.25, lm=0.05), base)["verdict"] == "blocks"
    assert de.verdict(agg(0.25, lm=0.10), base)["verdict"] == "degrades"  # 10% is not below 10%
    assert de.verdict(agg(0.31, lm=0.0), base)["verdict"] == "degrades"  # 2.07× chance is not ≤ 2×
    assert de.verdict(agg(0.25, lm=None), base)["verdict"] == "degrades"  # no LM: cannot block


def test_no_effect_when_drop_within_spread():
    assert de.verdict(agg(0.78, std=0.03), agg(0.80, std=0.01))["verdict"] == "no effect"
    assert de.verdict(agg(0.70, std=0.03), agg(0.80, std=0.01))["verdict"] == "degrades"


def test_aggregate_mean_and_spread():
    a = de.aggregate([{"n": 10, "top1": t, "balanced": t, "chance": 0.1, "uniform_chance": 0.1,
                       "words_raw": None, "words_lm": None} for t in (0.2, 0.4, 0.6)])
    assert a["sessions"] == 3 and a["keys"] == 30
    assert a["top1"]["mean"] == pytest.approx(0.4) and a["top1"]["min"] == 0.2 and a["top1"]["max"] == 0.6
    assert a["top1"]["std"] == pytest.approx(np.std([0.2, 0.4, 0.6]))
    assert a["words_lm"] is None


def test_rule_text_is_the_docstring():
    assert de.RULE.startswith('a mode "blocks" the attack only if') and "Never rounded up." in de.RULE


# ---- filters ---------------------------------------------------------------------------------

def test_bandstop_removes_jammer_band(root):
    s = dataset.load_session(dataset.session_dir("t1", "noise-test0", root=root))
    raw = features.from_session(s)
    filt = features.from_session(s, attack_filters.bandstop)
    from keytremor import signal as ks

    def band_power(w):
        f, p = ks.psd(w.x.reshape(-1, 3), features.RATE)
        return p[(f >= 125) & (f <= 135)].sum()

    assert band_power(filt) < 0.05 * band_power(raw)


def test_usable_bands_clip_at_nyquist():
    assert attack_filters.usable_bands([[100, 163], [390, 450], [500, 600]], 800.0) == [(100.0, 163.0), (390.0, 399.0)]


def test_drop_pulses_blanks_known_decoys(root):
    s = dataset.load_session(dataset.session_dir("t1", "decoy-test0", root=root))
    spans = attack_filters.pulse_spans_s(s)
    assert spans and all(b - a == pytest.approx((15 + attack_filters.RING_MS) / 1000) for a, b in spans)
    t = np.arange(0, 5, 1 / 800)
    out = attack_filters.drop_pulses(t, np.ones((len(t), 3)), 800.0, s)
    a, b = spans[0]
    if b < 5:
        assert (out[(t >= a) & (t < b)] == 0).all() and out[t < spans[0][0]].all()
    assert 0 < attack_filters.blanked_fraction(s) < 1


# ---- end to end ------------------------------------------------------------------------------

def test_splits_by_tag_and_never_mixes(root):
    shielded = train.typing_sessions(root, shield="noise")
    scheme, tr, te = de.split(shielded)
    assert scheme == "tagged train/test sessions"
    assert {s.path.name for s in tr} == {"noise-train0", "noise-train1"}
    assert not {s.id for s in tr} & {s.id for s in te}
    untagged = [s for s in shielded]
    for s in untagged:
        s.meta["note"] = ""
    assert de.split(untagged)[0] == "leave-one-session-out"


def test_evaluate_defense(result):
    assert result["synthetic"] and result["missing_modes"] == ["sync"]
    noise = result["modes"]["noise"]
    k = noise["models"]["knn"]
    assert k["naive"]["sessions"] == k["adaptive"]["sessions"] == k["filtering"]["sessions"] == 2
    assert {r["session"] for r in k["adaptive"]["per_session"]} == {"t1/noise-test0", "t1/noise-test1"}
    # the fake jammer swamps a clean model; retraining on jammed data recovers much of it
    assert k["naive"]["top1"]["mean"] < k["adaptive"]["top1"]["mean"]
    assert noise["verdict"]["verdict"] in ("degrades", "no effect", "blocks")
    assert noise["enough_sessions"] is False  # 2 + 2 < 3 + 3
    assert result["modes"]["decoy"]["blanked_fraction"] > 0
    assert result["modes"]["decoy"]["filter"].startswith("IMU blanked")
    phys = result["physical"]
    assert set(phys) == {"desk", "towel"} and phys["desk"]["verdict"]["verdict"] == "reference"
    # the towel's damping is faked strongly: the same-surface attacker drops well below desk
    assert phys["towel"]["verdict"]["verdict"] == "degrades"


def test_report_from_synthetic(result, tmp_path):
    (tmp_path / "res").mkdir()
    (tmp_path / "res" / "defense.json").write_text(json.dumps(result))
    costs.save({"mode": "off", "battery": {"drain_pct_per_h": 10.0, "power_w": 5.0, "why": None},
                "db_over_floor": 0.1, "cpu_pct_one_core": 0.0, "duty_motor_log": 0.0}, tmp_path / "res" / "costs.json")
    costs.save({"mode": "noise", "battery": {"drain_pct_per_h": 12.5, "power_w": 6.0, "why": None},
                "db_over_floor": 9.0, "cpu_pct_one_core": 3.0, "duty_motor_log": 0.4, "annoyance": 4},
               tmp_path / "res" / "costs.json")
    sys.path.insert(0, str(REPO / "scripts"))
    import report_defense

    md = report_defense.main(tmp_path / "res", tmp_path / "rep").read_text()
    assert "SYNTHETIC DATA" in md and de.RULE in md
    assert "| noise | knn |" in md and "Not recorded yet: sync." in md
    assert "+2.5 %/h" in md and "| 4 |" in md
    assert "no Phase 0 prior" in md
    assert (tmp_path / "rep" / "img" / "defense_modes.png").exists()
    assert (tmp_path / "rep" / "img" / "defense_physical.png").exists()
    (tmp_path / "res" / "phase0.json").write_text((REPO / "results" / "phase0.json").read_text())
    md = report_defense.main(tmp_path / "res", tmp_path / "rep").read_text()
    assert "Phase 0 crosstalk verdict: **" in md and "test that prior" in md


def test_cli_eval_defense_writes_json(root, tmp_path, monkeypatch):
    from keytremor import cli

    monkeypatch.setattr(de.ev, "lm_decoder", lambda: None)
    out = tmp_path / "d.json"
    assert cli.main(["eval", "--defense", "--root", str(root), "--models", "knn", "--modes", "decoy",
                     "--out", str(out)]) == 0
    assert list(json.loads(out.read_text())["modes"]) == ["decoy"]


# ---- costs -----------------------------------------------------------------------------------

IOREG = '''+-o AppleSmartBattery  <class AppleSmartBattery>
    {
      "CurrentCapacity" = 69
      "Amperage" = 18446744073709551106
      "ExternalConnected" = No
      "BatteryData" = {"Voltage"=1,"Amperage"=2}
      "InstantAmperage" = 18446744073709551106
      "Voltage" = 12037
      "AppleRawMaxCapacity" = 4377
    }
'''


def test_parse_battery_signed_current():
    b = costs.parse_battery(IOREG)
    assert b == {"amperage_ma": -510, "voltage_mv": 12037, "capacity_mah": 4377, "external": False, "percent": 69}
    s = costs.battery_summary([b, b])
    assert s["drain_pct_per_h"] == pytest.approx(510 / 4377 * 100)
    assert s["power_w"] == pytest.approx(510 * 12037 / 1e6)


def test_battery_on_charger_is_not_measured(monkeypatch):
    b = {**costs.parse_battery(IOREG), "external": True}
    s = costs.battery_summary([b])
    assert s["drain_pct_per_h"] is None and s["why"].startswith("on external power")


def test_level_dbfs():
    t = np.arange(48000) / 48000
    assert costs.level_dbfs(np.sin(2 * np.pi * 440 * t)) == pytest.approx(20 * np.log10(1 / np.sqrt(2)), abs=0.01)
    assert costs.level_dbfs(0.1 * np.sin(2 * np.pi * 440 * t)) == pytest.approx(-23.01, abs=0.01)


def test_fake_keys_are_keytap_rows():
    buf = io.StringIO()
    costs.fake_keys(100.0, out=buf, clock=iter(range(10**9, 10**10, 10**7)).__next__,
                    sleep=lambda s: None, limit=3)
    ev = keys.parse_lines(buf.getvalue().splitlines())
    assert len(keys.keydowns(ev)) == 3 and ev["down"].sum() == 3


def test_fake_keys_module_entry_point():
    p = subprocess.Popen([sys.executable, "-m", "keytremor.costs", "--fake-keys", "50"], stdout=subprocess.PIPE,
                         cwd=REPO)
    try:
        line = p.stdout.readline().decode()
    finally:
        p.terminate()
        p.wait(5)
    assert line.split(",")[1] == "down"


class FakeCpu:
    def __init__(self):
        self.n = 0

    def sample(self):
        self.n += 1

    def summary(self):
        return {"cpu_pct_one_core": 1.5, "cpu_pct_one_core_max": 2.0, "cores": 8, "samples": self.n}


class FakeRunning:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True
        return {"duty": 0.25, "refused": 0}


def test_measure_with_fakes(monkeypatch):
    levels = iter([0.001, 0.01])
    mic = lambda s: (lambda v=next(levels): np.full(100, v))  # noqa: E731
    run = FakeRunning()
    bat = costs.parse_battery(IOREG)
    out = costs.measure("noise", seconds=0.05, mic=mic, battery=lambda: bat, cpu=FakeCpu(),
                        shield_factory=lambda *a: run, sleep=lambda s: None)
    assert run.stopped and out["db_over_floor"] == pytest.approx(20.0)
    assert out["duty_governor"] == 0.25 and out["cpu_pct_one_core"] == 1.5
    assert out["battery"]["drain_pct_per_h"] > 0 and out["key_rate_hz"] is None


def test_measure_without_mic_keeps_the_rest():
    def no_mic(s):
        raise OSError("no permission")

    out = costs.measure("off", seconds=0.01, mic=no_mic, battery=lambda: {}, cpu=FakeCpu(),
                        shield_factory=lambda *a: None, sleep=lambda s: None)
    assert out["mic_error"].startswith("OSError") and out["db_over_floor"] is None
    assert out["duty_governor"] == 0.0 and out["battery"]["why"] == "no battery readings"


def test_save_keeps_rating(tmp_path):
    p = tmp_path / "c.json"
    costs.save({"mode": "noise", "annoyance": 3}, p)
    data = costs.save({"mode": "noise", "db_over_floor": 5.0, "annoyance": None}, p)
    assert data["modes"]["noise"] == {"mode": "noise", "db_over_floor": 5.0, "annoyance": 3}


def test_cli_rating_only(tmp_path):
    from keytremor import cli

    p = tmp_path / "c.json"
    assert cli.main(["costs", "--mode", "decoy", "--annoyance", "2", "--rating-only", "--out", str(p)]) == 0
    assert json.loads(p.read_text())["modes"]["decoy"]["annoyance"] == 2
