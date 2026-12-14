import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import synth
from keytremor import cli, dataset, imu, keys, record
from keytremor import shield
from keytremor.haptic import HapticDriver, SafetyGovernor
from keytremor.shield import bands, latency
from keytremor.shield.base import IDLE_NS
from keytremor.shield.runner import KeyFeed, Runner, clock_ns, load_pulses

PLAN = bands.MotorPlan([3000.0], [(100.0, 160.0)])
MS = 1_000_000

REPLY_C = r"""
#include <stdio.h>
#include <string.h>
#include <time.h>
int main(void) {
    char buf[4096];
    setvbuf(stdout, NULL, _IOLBF, 0);
    while (fgets(buf, sizeof buf, stdin)) {
        if (strstr(buf, "\"stop\"")) return 0;
        printf("{\"ok\":true,\"kr\":0,\"t_ns\":%llu,\"d_ms\":1}\n",
               (unsigned long long)clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
    }
    return 0;
}
"""


@pytest.fixture(autouse=True)
def kt_home(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYTREMOR_HOME", str(tmp_path / "home"))


@pytest.fixture
def fake_haptic(tmp_path):
    """Stand-in kt-haptic: one {"ok","t_ns"} reply per command, like the real helper."""
    path = tmp_path / "bin" / "kt-haptic"
    path.parent.mkdir()
    src = tmp_path / "reply.c"
    src.write_text(REPLY_C)
    subprocess.run(["cc", "-o", str(path), str(src)], check=True)
    yield path
    subprocess.run(["pkill", "-f", str(path)])


def fake_keytap(n=5, gap_s=0.15):
    """Emits n key-down rows stamped on the mach clock, then idles until killed."""
    code = ("import sys,time\n"
            f"for i in range({n}):\n"
            "    t=time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)\n"
            "    print(f'{t},down,0,a,{t},0'); print(f'{t+50000000},up,0,a,{t},0'); sys.stdout.flush()\n"
            f"    time.sleep({gap_s})\n"
            "time.sleep(60)\n")
    return [sys.executable, "-c", code]


def rng(seed=0):
    return np.random.default_rng(seed)


# --- bands ---------------------------------------------------------------------------------

def crosstalk(overlap=True):
    steps = [{"f_hz": f, "ok": True, "max_excess_db": e, "peak_imu_hz": p}
             for f, e, p in [(100.0, 4.4, 75.0), (500.0, 1.0, 300.0), (3011.79, 7.9, 130.0)]]
    ob = [{"lo_hz": 100.0, "hi_hz": 162.7, "motor_hz": [3011.79]}] if overlap else []
    return {"steps": steps, "overlap_bands": ob}


def test_plan_uses_phase0_overlap_pool():
    plan = bands.from_crosstalk(crosstalk())
    assert plan.motor_hz == [3011.79] and plan.source == "phase0 overlap"
    assert plan.imu_bands_hz == [(100.0, 162.7)]  # aliased peak 130 Hz merged into the band


def test_plan_falls_back_and_says_so():
    plan = bands.from_crosstalk(crosstalk(overlap=False))
    assert plan.motor_hz == [100.0, 500.0, 3011.79]
    assert plan.source.startswith("fallback")
    assert len(plan.imu_bands_hz) == 3


def test_plan_loads_committed_phase0():
    plan = bands.load()
    assert plan.motor_hz and all(lo < hi for lo, hi in plan.imu_bands_hz)


# --- modes ---------------------------------------------------------------------------------

def drive(mode, seconds, keys_at_s=(), dt_ms=1.0):
    """Run a mode on a fake clock. Returns [(t_ns, tones)]."""
    out, ks = [], sorted(int(k * 1e9) for k in keys_at_s)
    for t in range(0, int(seconds * 1000 / dt_ms)):
        now = int(t * dt_ms * MS)
        while ks and ks[0] <= now:
            tones = mode.on_key(ks.pop(0), now)
            if tones:
                out.append((now, tones))
        if now >= mode.next_ns:
            tones = mode.on_tick(now)
            if tones:
                out.append((now, tones))
    return out


def test_noise_duty_tones_and_strength():
    m = shield.make("noise", PLAN, seed=1)
    fired = drive(m, 60, dt_ms=5)
    on = sum(max(t.d_ms for t in tones) for _, tones in fired) / 1000
    assert 0.3 < on / 60 < 0.5
    for _, tones in fired:
        assert 1 <= len(tones) <= 3
        assert sum(t.s for t in tones) <= 1.0 + 1e-9
        assert all(abs(t.f - 3000) <= 150 for t in tones)
        assert all(20 <= t.d_ms <= 200 for t in tones)


def test_burst_only_while_typing():
    m = shield.make("burst", PLAN, seed=2)
    assert drive(m, 2) == []
    m = shield.make("burst", PLAN, seed=2)
    fired = drive(m, 5, keys_at_s=[1.0, 1.2, 1.4])
    times = [t / 1e9 for t, _ in fired]
    assert times and min(times) == pytest.approx(1.0)
    assert max(times) < 1.4 + m.hold_s
    assert m.next_ns == IDLE_NS


def test_decoy_between_keys_only():
    m = shield.make("decoy", PLAN, seed=3)
    assert drive(m, 3) == []  # no typing → no decoys
    m = shield.make("decoy", PLAN, seed=3)
    keys_at = np.arange(1.0, 11.0, 0.25)
    fired = drive(m, 12, keys_at_s=keys_at)
    assert len(fired) > 10
    for t, tones in fired:
        since = t / 1e9 - keys_at[keys_at <= t / 1e9 + 1e-9].max()
        assert since >= m.quiet_ms / 1000 - 1e-9
        assert len(tones) == 2 and all(8 <= x.d_ms <= 25 for x in tones)


def test_sync_one_pulse_per_key():
    m = shield.make("sync", PLAN, seed=4)
    fired = drive(m, 2, keys_at_s=[0.5, 1.0])
    assert [t for t, _ in fired] == [int(0.5e9), int(1e9)]
    assert m.on_tick(0) is None


def test_unknown_mode():
    with pytest.raises(ValueError):
        shield.make("loud", PLAN)


def test_params_record_bands_and_detector():
    p = shield.make("burst", PLAN).params()
    assert p["detector"] == "key-events" and p["imu_bands_hz"] == [[100.0, 160.0]]
    assert p["motor_hz"] == [3000.0]


# --- runner + helpers ----------------------------------------------------------------------

def test_runner_sync_logs_key_send_and_actuation(fake_haptic, tmp_path):
    out = tmp_path / "shield.jsonl"
    run = shield.Running("sync", out, seed=0, plan=PLAN, helper=fake_haptic,
                         keytap_cmd=fake_keytap(n=4))
    time.sleep(1.0)
    summary = run.stop()
    rows = load_pulses(out)
    assert summary["pulses"] == 4 and summary["mode"] == "sync"
    assert summary["params"]["motor_hz"] == [3000.0]
    for r in rows:
        assert r["cause"] == "key" and r["ok"]
        assert r["t_key_ns"] <= r["t_send_ns"] <= r["t_act_ns"]
    assert subprocess.run(["pgrep", "-f", str(fake_haptic)], capture_output=True).returncode == 1


def test_runner_respects_governor(fake_haptic):
    class Greedy(shield.Noise):
        def on_tick(self, now):
            self.next_ns = now + 50 * MS
            return self.pool_tones(1, 1.0, 400.0, 0.0)

    gov = SafetyGovernor(window_s=1.0)
    drv = HapticDriver(governor=gov, helper=fake_haptic)
    drv.start()
    r = Runner(Greedy(PLAN, rng()), drv)
    r.run(seconds=2.0)
    drv.close()
    assert any(row.get("refused") or row["tones"][0][2] < 400 for row in r.rows)
    ends = [b for _, b in gov.intervals]
    for t in np.linspace(min(a for a, _ in gov.intervals), max(ends), 200):
        assert gov.on_time(t - 1.0, t) <= 0.5 + 1e-6


def test_keyfeed_drops_key_ups():
    proc = subprocess.Popen(fake_keytap(n=3, gap_s=0.01), stdout=subprocess.PIPE)
    feed = KeyFeed(proc)
    got = [feed.get(2.0) for _ in range(3)]
    assert all(isinstance(t, int) for t in got) and feed.get(0.2) is None
    feed.close()
    assert proc.poll() is not None


def test_record_saves_shield_summary(tmp_path):
    rec, events = synth.make_session(text="ab", seed=3)
    src = tmp_path / "imu.src"
    rec.tofile(src)
    ksrc = tmp_path / "keys.src"
    dataset.write_keys(ksrc, events)
    emit = ("import sys,time; sys.stdout.buffer.write(open(sys.argv[1],'rb').read());"
            "sys.stdout.flush(); time.sleep(60)")
    p = argparse.ArgumentParser()
    record.add_args(p)
    args = p.parse_args(["--typist", "t1", "--root", str(tmp_path / "data"), "--session", "s1",
                         "--seconds", "0.1", "--shield", "noise"])

    class FakeShield:
        stopped = False

        def stop(self):
            FakeShield.stopped = True
            return {"mode": "noise", "pulses": 3}

    d = record.run(args, [sys.executable, "-c", emit, str(src)],
                   [sys.executable, "-c", emit, str(ksrc)], shield_factory=lambda a, d: FakeShield())
    meta = dataset.load_session(d).meta
    assert FakeShield.stopped and meta["shield"] == "noise"
    assert meta["shield_run"] == {"mode": "noise", "pulses": 3}


def test_cli_shield_args():
    a = cli.build_parser().parse_args(["shield", "--mode", "decoy", "--seconds", "2"])
    assert a.mode == "decoy" and a.seconds == 2.0
    assert cli.main(["shield", "--mode", "off"]) == 0


# --- latency -------------------------------------------------------------------------------

def rest_with_bumps(delays_ms, rate=800.0, seconds=3.0, at_s=(0.5, 1.0, 1.5, 2.0), amp=0.02):
    rg = rng(5)
    n = int(seconds * rate)
    t = synth.T0_NS + (np.arange(n) / rate * 1e9).astype(np.int64)
    g = rg.normal(0, 0.0005, (n, 3))
    g[:, 2] -= 1
    acts = []
    for a, dly in zip(at_s, delays_ms):
        i = int((a + dly / 1000) * rate)
        ring = np.sin(2 * np.pi * 130 * np.arange(40) / rate) * amp
        g[i:i + 40, 0] += ring
        acts.append(int(synth.T0_NS + a * 1e9))
    recs = np.zeros(n, dtype=imu.RECORD_DTYPE)
    recs["t_ns"] = t
    recs["x"], recs["y"], recs["z"] = (g * imu.SCALE).astype(np.int32).T
    return recs, acts


def test_probe_finds_actuation_to_imu_delay():
    recs, acts = rest_with_bumps([10, 12, 10, 11])
    replies = [{"ok": True, "t_ns": a} for a in acts]
    out = latency.probe_from(recs, replies, [a - 2 * MS for a in acts])
    assert out["visible_fraction"] == 1.0
    assert 5 <= out["act_to_visible_ms"]["median"] <= 15
    assert out["send_to_act_ms"]["median"] == pytest.approx(2.0)


def test_probe_reports_invisible_pulses():
    recs, acts = rest_with_bumps([10, 10, 10, 10], amp=0.0)
    out = latency.probe_from(recs, [{"ok": True, "t_ns": a} for a in acts], acts)
    assert out["visible_fraction"] < 0.5
    assert latency.verdict({"median": 1.0}, None, out) == "not visible"


def test_keystroke_timing_on_synth():
    rec, events = synth.make_session(seed=1)
    sess = dataset.Session(Path("x"), rec, events, {})
    t = latency.keystroke_timing(sess)
    assert 0 <= t["peak_ms"]["median"] <= 40
    assert t["end_ms"]["median"] >= t["peak_ms"]["median"]


def test_verdict_rule():
    timing = {"peak_ms": {"median": 10.0}, "end_ms": {"median": 60.0}}
    probe = {"visible_fraction": 1.0}
    assert latency.verdict({"median": 8.0}, timing, probe) == "overlaps the peak"
    assert latency.verdict({"median": 30.0}, timing, probe) == "overlaps the tail only"
    assert latency.verdict({"median": 90.0}, timing, probe) == "too late"
    assert latency.verdict({"n": 0}, None, probe).startswith("unknown")


def test_ev_lag_units(tmp_path):
    t0 = 5 * 10**12
    lines = [f"{t0 + i * 10**8},down,0,a,{int((t0 + i * 10**8 - 2 * MS) * 3 / 125)},0" for i in range(5)]
    (tmp_path / "k.csv").write_text("\n".join(lines) + "\n")
    out = latency.ev_lag_ms(tmp_path / "k.csv")
    assert out["unit"] == "mach ticks" and out["median"] == pytest.approx(2.0, abs=0.01)


def test_measure_sync_session(tmp_path):
    rec, events = synth.make_session(seed=2)
    d = dataset.write_session(tmp_path / "v1" / "t" / "s", rec, events,
                              {"typist": "t", "surface": "desk", "shield": "sync"})
    downs = keys.keydowns(events)["t_ns"]
    rows = [{"cause": "key", "t_key_ns": int(k), "t_send_ns": int(k) + MS,
             "t_act_ns": int(k) + 3 * MS, "ok": True} for k in downs]
    (d / "shield.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ref = dataset.Session(d, rec, events, {})
    probe = {"visible_fraction": 1.0, "act_to_visible_ms": {"median": 200.0}}
    out = latency.measure(d, probe=probe, reference=ref)
    assert out["pulses"] == len(downs)
    assert out["key_to_act_ms"]["median"] == pytest.approx(3.0)
    assert out["key_to_visible_ms"]["median"] == pytest.approx(203.0)
    assert out["verdict"] == "too late" and out["before_peak"] == 0.0
