"""Synthetic shielded sessions for the defense eval: synth.py typing plus a fake jammer.

The jammer lands in one IMU band (JAM_HZ, listed in the plan's imu_bands_hz):
- noise / burst: a continuous tone with random amplitude steps, stronger than keystrokes;
- sync: a strong tone burst starting at each key-down;
- decoy: fake keystroke transients (random classes) between real keys, logged in shield.jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import synth
from keytremor import dataset, imu, keys
from keytremor.shield import write_pulses
from keytremor.shield.runner import PULSES_FILE

JAM_HZ = 130.0
PLAN = {"motor_hz": [3011.79], "imu_bands_hz": [[120.0, 140.0]], "source": "synthetic"}


def tone(t: np.ndarray, amp: np.ndarray) -> np.ndarray:
    ring = amp * np.sin(2 * np.pi * JAM_HZ * t)
    return ring[:, None] * np.array([1.0, 1.0, 1.0])[None, :]


def add_g(rec: np.ndarray, extra_g: np.ndarray) -> None:
    for i, ax in enumerate("xyz"):
        rec[ax] = np.round(rec[ax] + extra_g[:, i] * imu.SCALE).astype(np.int32)


def jam(mode: str, rec, events, rng, amp_g=0.06) -> list[dict]:
    """Add the jammer to rec in place. Returns shield.jsonl rows."""
    t_ns = rec["t_ns"].astype(np.int64)
    t = (t_ns - synth.T0_NS) / 1e9
    downs = keys.keydowns(events)
    rows = []
    if mode in ("noise", "burst"):
        steps = np.repeat(rng.uniform(0.3, 1.0, len(t) // 80 + 1), 80)[:len(t)]
        add_g(rec, tone(t, amp_g * steps))
        rows.append({"t_send_ns": int(t_ns[0]), "t_act_ns": int(t_ns[0]), "cause": "tick",
                     "tones": [[3011.79, 0.5, 200.0]]})
    elif mode == "sync":
        amp = np.zeros(len(t))
        for d in downs:
            a = (int(d["t_ns"]) - synth.T0_NS) / 1e9 + 0.004
            amp[(t >= a) & (t < a + 0.04)] = amp_g
            rows.append({"t_key_ns": int(d["t_ns"]), "t_send_ns": int(d["t_ns"]) + 2_000_000,
                         "t_act_ns": int(d["t_ns"]) + 4_000_000, "cause": "key", "tones": [[3011.79, 0.5, 40.0]]})
        add_g(rec, tone(t, amp))
    elif mode == "decoy":
        g = np.zeros((len(t), 3))
        times = (downs["t_ns"].astype(np.int64) - synth.T0_NS) / 1e9
        for a, b in zip(times[:-1], times[1:]):
            if b - a < 0.2:
                continue
            at = a + rng.uniform(0.09, b - a - 0.09)
            i = int(np.searchsorted(t, at))
            lab = int(rng.integers(0, len(keys.CLASSES)))
            seg = synth.transient(lab, keys.CLASSES[lab], min(64, len(t) - i), 800.0, 0.02)
            g[i:i + len(seg)] += seg
            rows.append({"t_send_ns": synth.T0_NS + int(at * 1e9), "t_act_ns": synth.T0_NS + int(at * 1e9),
                         "cause": "tick", "tones": [[3011.79, 0.5, 15.0], [120.0, 0.5, 15.0]]})
        add_g(rec, g)
    return rows


def write_shield_session(root: Path, typist: str, sid: str, mode: str, text: str, seed: int,
                         surface: str = "desk", note: str = "", **imu_kw) -> Path:
    rng = np.random.default_rng(seed)
    ev, end_s = synth.typing_events(text, rng, typo_rate=0.05)
    rec = synth.make_imu(ev, end_s, rng=rng, **imu_kw)
    rows = jam(mode, rec, ev, rng) if mode != "none" else []
    meta = {"typist": typist, "surface": surface, "shield": mode, "corpus": "v1", "synthetic": True,
            "dataset_version": dataset.VERSION, "os": "synthetic", "machine": "synthetic", "note": note}
    if mode != "none":
        meta["shield_run"] = {"mode": mode, "params": {"mode": mode, **PLAN}, "duty": 0.3,
                              "refused": 0, "truncated": 0, "pulses_file": PULSES_FILE}
    d = dataset.write_session(dataset.session_dir(typist, sid, root=root), rec, ev, meta)
    if rows:
        write_pulses(d / PULSES_FILE, rows)
    return d


def write_defense_sessions(root: Path, modes=("noise", "decoy"), chars: int = 260, per_role: int = 2):
    """Clean desk/lap/towel sessions plus per mode `per_role` train + `per_role` test sessions."""
    from keytremor import corpus

    text = corpus.load()
    n = 0

    def slice_():
        nonlocal n
        n += 1
        a = (n * chars) % max(1, len(text) - chars)
        return text[a:a + chars].strip()

    for i in range(3):
        write_shield_session(root, "t1", f"clean-desk{i}", "none", slice_(), 200 + i)
    for i in range(2):
        write_shield_session(root, "t1", f"clean-towel{i}", "none", slice_(), 210 + i, surface="towel", amp_g=0.003)
    for m in modes:
        for r in ("train", "test"):
            for i in range(per_role):
                write_shield_session(root, "t1", f"{m}-{r}{i}", m, slice_(), 300 + n, note=f"defense-{r}")
    return json.dumps({"modes": list(modes)})
