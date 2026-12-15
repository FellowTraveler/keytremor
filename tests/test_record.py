import argparse
import sys

import numpy as np

import synth
from keytremor import cli, dataset, edits, record


def fake_helpers(tmp_path):
    rec, events = synth.make_session(text="ab", seed=3)
    imu_src = tmp_path / "imu.src"
    rec.tofile(imu_src)
    keys_src = tmp_path / "keys.src"
    dataset.write_keys(keys_src, events)
    # Emit the data, then idle until killed (like the real helpers).
    emit = ("import sys,time; sys.stdout.buffer.write(open(sys.argv[1],'rb').read());"
            "sys.stdout.flush(); time.sleep(60)")
    return [sys.executable, "-c", emit, str(imu_src)], [sys.executable, "-c", emit, str(keys_src)], rec, events


def args_for(tmp_path, **kw):
    p = argparse.ArgumentParser()
    record.add_args(p)
    a = p.parse_args(["--typist", "t1", "--root", str(tmp_path / "data"), "--session", "s1"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_record_writes_session_and_kills_helpers(tmp_path):
    imu_cmd, keys_cmd, rec, events = fake_helpers(tmp_path)
    answers = []

    def ask(p):
        answers.append(p)
        return "typed"

    d = record.run(args_for(tmp_path, lines=2), imu_cmd, keys_cmd, ask=ask)
    assert len(answers) == 2
    logged = edits.read_prompts(d / edits.PROMPTS_FILE)
    assert [r["typed"] for r in logged] == ["typed", "typed"]
    assert all(r["t_shown_ns"] <= r["t_done_ns"] for r in logged)
    assert (d / edits.EDITS_FILE).exists() and "edits" in dataset.load_session(d).meta
    s = dataset.load_session(d)
    assert np.array_equal(s.imu, rec)
    assert np.array_equal(s.keys, events)
    assert s.meta["complete"] is True and s.meta["prompt_lines"] == 2
    assert s.meta["corpus"] == "v1" and s.meta["typist"] == "t1"
    assert set(s.meta["helpers"]) == {"kt-imu", "kt-haptic", "kt-keytap", "kt-hidtime"}
    assert s.meta["imu_samples"] == len(rec)


def test_record_seconds_mode_has_no_prompts(tmp_path):
    imu_cmd, keys_cmd, _, _ = fake_helpers(tmp_path)
    d = record.run(args_for(tmp_path, seconds=0.1, note="rest"), imu_cmd, keys_cmd,
                   ask=lambda _: (_ for _ in ()).throw(AssertionError("prompted")))
    meta = dataset.load_session(d).meta
    assert meta["corpus"] is None and meta["note"] == "rest" and meta["prompt_lines"] == 0


def test_record_interrupt_marks_incomplete(tmp_path):
    imu_cmd, keys_cmd, _, _ = fake_helpers(tmp_path)

    calls = []

    def ctrl_c(_):
        calls.append(1)
        if len(calls) > 2:
            raise KeyboardInterrupt
        return "x"

    d = record.run(args_for(tmp_path), imu_cmd, keys_cmd, ask=ctrl_c)
    meta = dataset.load_session(d).meta
    assert meta["complete"] is False and meta["prompt_lines"] == 2


def test_cli_record_args():
    a = cli.build_parser().parse_args(["record", "--typist", "x", "--surface", "lap"])
    assert a.surface == "lap" and a.shield == "none" and a.corpus == "v1"


def test_record_with_gyro_writes_gyro_bin(tmp_path):
    imu_cmd, keys_cmd, rec, _ = fake_helpers(tmp_path)
    gyro = rec.copy()
    gyro["x"] //= 3
    gyro_src = tmp_path / "gyro.src"
    gyro.tofile(gyro_src)
    gyro_cmd = imu_cmd[:-1] + [str(gyro_src)]
    d = record.run(args_for(tmp_path, seconds=0.1), imu_cmd, keys_cmd, gyro_cmd=gyro_cmd)
    s = dataset.load_session(d)
    assert np.array_equal(s.gyro, gyro) and np.array_equal(s.imu, rec)
    assert s.meta["sensors"] == ["accel", "gyro"] and s.meta["gyro_samples"] == len(gyro)


def test_record_without_gyro_is_accel_only(tmp_path):
    imu_cmd, keys_cmd, _, _ = fake_helpers(tmp_path)
    d = record.run(args_for(tmp_path, seconds=0.1), imu_cmd, keys_cmd)
    s = dataset.load_session(d)
    assert s.gyro is None and s.meta["sensors"] == ["accel"] and not (d / dataset.GYRO_FILE).exists()
    assert s.meta["hid_timing"] is False and not (d / dataset.HID_FILE).exists()


def test_record_writes_hid_stream_when_given(tmp_path):
    from keytremor import hidtime

    imu_cmd, keys_cmd, _, _ = fake_helpers(tmp_path)
    hid_src = tmp_path / "hid.src"
    hid_src.write_bytes(b"100000000,0.1,50,200\n101000000,0.05,51,201\n180000000,80,0.1,280\n")
    emit = ("import sys,time; sys.stdout.buffer.write(open(sys.argv[1],'rb').read());"
            "sys.stdout.flush(); time.sleep(60)")
    hid_cmd = [sys.executable, "-c", emit, str(hid_src)]
    d = record.run(args_for(tmp_path, seconds=0.2), imu_cmd, keys_cmd, hid_cmd=hid_cmd)
    s = dataset.load_session(d)
    assert s.meta["hid_timing"] is True and (d / dataset.HID_FILE).exists()
    on = hidtime.session_onsets(d, kind="keydown")  # the two key-downs, duplicate debounced away
    assert list(on) == [100000000]


def test_cli_record_no_gyro_flag():
    a = cli.build_parser().parse_args(["record", "--typist", "x", "--no-gyro"])
    assert a.no_gyro is True
