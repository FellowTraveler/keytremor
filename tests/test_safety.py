import os
import subprocess
import time

import pytest

from keytremor import haptic, paths, stop
from keytremor.haptic import SafetyGovernor, Tone


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture(autouse=True)
def kt_home(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYTREMOR_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def tone(ms, f=200.0, s=1.0):
    return [Tone(f, s, ms)]


def test_strength_clamped_to_normal_max():
    out = haptic.clamp_tones([Tone(200, 0.9, 10), Tone(400, 0.9, 10), Tone(9000, 2.0, 5000)])
    assert sum(t.s for t in out) == pytest.approx(1.0)
    assert out[2].f == haptic.MAX_HZ
    assert out[2].d_ms == haptic.MAX_COMMAND_MS


def test_duty_window_caps_at_half():
    clock = FakeClock()
    g = SafetyGovernor(clock=clock)
    granted = 0.0
    # Try to run the motor continuously for 20 s in 100 ms commands.
    for _ in range(200):
        out = g.admit(tone(100))
        granted += max((t.d_ms for t in out), default=0)
        clock.t += 0.1
        # Invariant: every 10 s window ending now holds at most 5 s.
        assert g.on_time(clock.t - 10, clock.t + 1) <= 5.0 + 1e-9
    assert g.refused > 0
    assert granted / 1000 <= 20 * 0.5 + 1e-6


def test_truncates_when_budget_partly_used():
    clock = FakeClock()
    g = SafetyGovernor(clock=clock)
    for _ in range(5):  # 4.5 s granted back-to-back, spaced out
        g.admit(tone(900))
        clock.t += 0.9
    out = g.admit(tone(900))
    assert out and out[0].d_ms == pytest.approx(500)
    assert g.truncated == 1
    assert g.admit(tone(100)) == []


def test_budget_recovers_after_window():
    clock = FakeClock()
    g = SafetyGovernor(clock=clock)
    for _ in range(6):
        g.admit(tone(1000))
        clock.t += 1.0
    assert g.admit(tone(1000)) == []
    clock.t += 10.0
    assert g.admit(tone(1000))[0].d_ms == pytest.approx(1000)


def test_back_to_back_commands_queue_not_overlap():
    clock = FakeClock()
    g = SafetyGovernor(clock=clock)
    for _ in range(10):  # 10 x 1 s sent at the same instant: only 5 s fits
        g.admit(tone(1000))
    assert g.on_time_s == pytest.approx(5.0)


def test_zero_duration_refused():
    assert SafetyGovernor().admit(tone(0)) == []


def test_motor_log_accumulates(kt_home):
    haptic.log_on_time(1.25, "a")
    haptic.log_on_time(0.75)
    assert haptic.total_logged_on_time() == pytest.approx(2.0)
    assert paths.motor_log().parent == kt_home


ECHO_C = r"""
#include <stdio.h>
int main(void) {
    char buf[4096];
    setvbuf(stdout, NULL, _IOLBF, 0);
    while (fgets(buf, sizeof buf, stdin)) fputs(buf, stdout);
    return 0;
}
"""


@pytest.fixture
def fake_helper(tmp_path):
    """A stand-in for kt-haptic that echoes stdin (a copied /bin/cat gets killed by code signing)."""
    path = tmp_path / "bin" / "kt-haptic"
    path.parent.mkdir()
    src = tmp_path / "echo.c"
    src.write_text(ECHO_C)
    subprocess.run(["cc", "-o", str(path), str(src)], check=True)
    yield path
    subprocess.run(["pkill", "-f", str(path)])


def test_driver_sends_governed_commands_and_logs(fake_helper):
    with haptic.HapticDriver(helper=fake_helper, note="test") as drv:
        assert paths.haptic_pidfile().exists()
        assert drv.play(tone(50))
        assert not drv.play(tone(0))
        time.sleep(0.2)
    assert not paths.haptic_pidfile().exists()
    assert drv.replies and drv.replies[0]["tones"][0]["d_ms"] == 50
    assert haptic.total_logged_on_time() == pytest.approx(0.05)


def test_keytremor_stop_kills_helper(fake_helper):
    proc = subprocess.Popen([str(fake_helper)], stdin=subprocess.PIPE)
    paths.haptic_pidfile().write_text(f"{proc.pid}\n")
    assert stop.is_helper(proc.pid)
    assert stop.stop() == 0
    assert proc.wait(timeout=3) is not None
    assert not paths.haptic_pidfile().exists()


def test_stop_ignores_reused_pid():
    paths.haptic_pidfile().write_text(f"{os.getpid()}\n")  # not a kt-haptic
    assert not stop.is_helper(os.getpid())
    assert stop.stop() == 0  # does not kill us


def test_sigterm_kills_helper_via_driver(fake_helper):
    drv = haptic.HapticDriver(helper=fake_helper)
    drv.start()
    pid = drv.proc.pid
    with pytest.raises(KeyboardInterrupt):
        drv._on_signal(15, None)
    assert not stop.is_helper(pid)


def test_truncated_grant_still_within_duty():
    """Shrinking a grant pulls its 10 s window back over older on-time; the cap must hold."""
    clock = FakeClock()
    clock.t = 10.4
    g = SafetyGovernor(clock=clock, intervals=[(1.0, 5.5)])
    granted = g.admit(tone(1000))
    assert granted and granted[0].d_ms == pytest.approx(500.0)
    for end in [10.4 + i / 100 for i in range(101)]:
        assert g.on_time(end - 10.0, end) <= 5.0 + 1e-9
