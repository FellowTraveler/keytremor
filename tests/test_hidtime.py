"""kt-hidtime parsing, classification and debounce (keytremor/hidtime.py), plus a probe/API
audit of the built helper when it is present."""

import subprocess

import numpy as np
import pytest

from keytremor import hidtime

MS = 1_000_000  # ns per ms


def row(t_ms, down, up, ptr):
    return (int(t_ms * MS), float(down), float(up), float(ptr))


# A synthetic reset stream: two real key-downs (one with a duplicate HID report 1 ms later),
# a key-up, and a pointer (trackpad) reset. Only the two key-downs are keystroke onsets.
STREAM = [
    row(100, 0.10, 50.0, 200.0),   # key-down at 100 ms
    row(101, 0.05, 51.0, 201.0),   # duplicate report of the same down, 1 ms later
    row(180, 80.0, 0.10, 280.0),   # key-up (dropped: not a key-down)
    row(300, 200.0, 120.0, 0.10),  # pointer / trackpad (dropped)
    row(400, 0.10, 220.0, 100.0),  # key-down at 400 ms
]


def arr(rows):
    return np.array(rows, dtype=hidtime.ROW_DTYPE)


def test_parse_lines_skips_garbage_and_handles_classify_column():
    text = ["100000000,0.1,50,200", "garbage", "", "200000000,0.2,0.1,9,keyup", "x,y,z,w"]
    a = hidtime.parse_lines(text)
    assert len(a) == 2
    assert a["t_ns"][0] == 100_000_000 and a["down_ms"][0] == pytest.approx(0.1)
    assert a["up_ms"][1] == pytest.approx(0.1)  # extra classify column ignored


def test_classify_picks_the_argmin_event_type():
    kinds = hidtime.classify(arr(STREAM))
    assert list(kinds) == ["keydown", "keydown", "keyup", "pointer", "keydown"]


def test_debounce_merges_bursts_within_window():
    t = np.array([100, 101, 110, 300], dtype=np.int64) * MS
    kept = hidtime.debounce(t, debounce_ms=4.0)
    assert list(kept / MS) == [100, 110, 300]  # 101 merged into 100


def test_onsets_keeps_only_debounced_keydowns():
    on = hidtime.onsets(arr(STREAM), kind="keydown", debounce_ms=4.0)
    assert list(on / MS) == [100, 400]  # up, pointer and the duplicate down are gone


def test_onsets_can_select_keyup_or_pointer():
    assert list(hidtime.onsets(arr(STREAM), kind="keyup") / MS) == [180]
    assert list(hidtime.onsets(arr(STREAM), kind="pointer") / MS) == [300]


def test_onset_times_s_is_relative_to_t0():
    t0 = 100 * MS
    s = hidtime.onset_times_s(arr(STREAM), t0, kind="keydown")
    assert s == pytest.approx([0.0, 0.3])  # 100 ms and 400 ms, minus the 100 ms t0


def test_empty_stream_is_safe():
    e = arr([])
    assert len(hidtime.classify(e)) == 0
    assert len(hidtime.onsets(e)) == 0
    assert hidtime.session_onsets("/nonexistent/session") is None


# ---- helper binary checks (skipped if not built) --------------------------------------------

def _built():
    return hidtime.HELPER.exists()


@pytest.mark.skipif(not _built(), reason="bin/kt-hidtime not built (run `make helpers`)")
def test_probe_reports_poll_rate_and_no_tcc():
    out = hidtime.probe()
    assert "poll_rate_hz=" in out and "tcc=none" in out
    hz = int(out.split("poll_rate_hz=")[1].split(" ")[0])
    assert hz > 100_000  # the BRUTUS threshold; we measured ~374 kHz on M5


@pytest.mark.skipif(not _built(), reason="bin/kt-hidtime not built")
def test_helper_links_no_tcc_gated_api():
    """Static proof of zero-prompt: the binary must not reference any tap / accessibility API."""
    syms = subprocess.run(["nm", "-u", str(hidtime.HELPER)], capture_output=True, text=True).stdout
    for gated in ("CGEventTapCreate", "PreflightListenEventAccess", "RequestListenEventAccess",
                  "AXIsProcessTrusted"):
        assert gated not in syms, f"{gated} must not be linked by kt-hidtime"
    assert "CGEventSourceSecondsSinceLastEventType" in syms
    assert "IORegistryEntryCreateCFProperty" in syms


def test_default_onsets_count_every_non_pointer_reset():
    # key-ups rarely reset HIDIdleTime and down/up labels are unreliable, so "key" = not pointer
    rows = arr(STREAM)
    kinds = hidtime.classify(rows)
    expect = hidtime.debounce(rows["t_ns"][kinds != "pointer"])
    assert list(hidtime.onsets(rows)) == list(expect)
