import struct

import numpy as np
import pytest

from keytremor import imu


def test_parse_lines_skips_garbage():
    lines = ["100,65536,0,-65536\n", "", "oops", "1,2,3", "200,1,2,3\n"]
    r = imu.parse_lines(lines)
    assert len(r) == 2
    assert r["t_ns"].tolist() == [100, 200]
    np.testing.assert_allclose(imu.to_g(r)[0], [1.0, 0.0, -1.0])


def test_parse_bin_matches_helper_layout():
    data = struct.pack("<Qiii", 1_000_000_000, 65536, -32768, 0)
    data += struct.pack("<Qiii", 1_001_250_000, 1, 2, 3)
    r = imu.parse_bin(data + b"\x01\x02")  # trailing partial record is dropped
    assert len(r) == 2
    assert r["t_ns"][1] == 1_001_250_000
    np.testing.assert_allclose(imu.to_g(r)[0], [1.0, -0.5, 0.0])


def test_record_size_is_20_bytes():
    assert imu.RECORD_DTYPE.itemsize == 20


def test_sample_rate():
    t = np.arange(801, dtype=np.uint64) * 1_250_000  # 800 Hz for 1 s
    r = np.zeros(len(t), dtype=imu.RECORD_DTYPE)
    r["t_ns"] = t
    assert imu.sample_rate(r) == pytest.approx(800.0)
    assert imu.sample_rate(r[:1]) == 0.0


def test_helper_cmd():
    cmd = imu.helper_cmd(binary=True, gyro=True, seconds=2, sudo=True, helper="kt-imu")
    assert cmd == ["sudo", "kt-imu", "--bin", "--gyro", "--seconds", "2"]
