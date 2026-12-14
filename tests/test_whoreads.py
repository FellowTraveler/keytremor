from pathlib import Path

from keytremor import whoreads

FIXTURE = Path(__file__).parent / "fixtures" / "ioreg_spu.txt"


def clients():
    return whoreads.parse(FIXTURE.read_text())


def test_parse_finds_every_creator():
    text = FIXTURE.read_text()
    assert len(clients()) == text.count("IOUserClientCreator")


def test_reader_on_accel_device_is_attributed():
    [c] = [c for c in clients() if c.process == "kt-imu"]
    assert c.sensor == "accel"
    assert c.client_class == "IOHIDLibUserClient"
    assert c.device_id == "0x100000a7d"
    assert not c.system


def test_default_selection_is_motion_only():
    sensors = {c.sensor for c in whoreads.select(clients(), show_all=False)}
    assert sensors <= {"accel", "gyro"}
    assert {"accel", "gyro"} <= sensors
    assert len(whoreads.select(clients(), show_all=True)) > len(whoreads.select(clients(), False))


def test_system_daemons_flagged(monkeypatch):
    monkeypatch.setattr(whoreads, "exe_path", lambda pid: whoreads.SYSTEM_PROCS["WindowServer"])
    procs = {c.process for c in clients() if c.system}
    assert "WindowServer" in procs


def test_daemon_name_alone_is_not_trusted(monkeypatch):
    monkeypatch.setattr(whoreads, "exe_path", lambda pid: "/tmp/locationd")
    assert not any(c.system for c in clients())


def test_diff_reports_open_and_close():
    cs = clients()
    old, new = set(cs[:-1]), set(cs[1:])
    opened, closed = whoreads.diff(old, new)
    assert opened == {cs[-1]} and closed == {cs[0]}


def test_unknown_usage_label():
    c = whoreads.Client(1, "x", "C", "0x1", "0x2", 0xFF00, 138)
    assert c.sensor == "usage 0xff00/138"


def test_parse_empty():
    assert whoreads.parse("") == []
