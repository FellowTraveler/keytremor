"""Synthetic sessions: fake IMU at rest with keystroke transients injected at key-downs.

Each class gets its own ring frequency and axis mix, so a per-key classifier can learn
it and a detector can find it. Left-hand keys push +x, right-hand keys -x.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from keytremor import dataset, imu, keys

T0_NS = 10**12
CODE_FOR = {}
for _code, _lab in sorted(keys.KEYCODES.items()):
    CODE_FOR.setdefault(_lab, _code)


def with_typos(text: str, rng, rate: float) -> list[str]:
    """The key sequence a typist produces: some letters first mistyped, then backspaced."""
    out = []
    for ch in text:
        if rate and ch.isalpha() and rng.random() < rate:
            wrong = rng.choice([c for c in "abcdefghijklmnopqrstuvwxyz" if c != ch])
            out += [str(wrong), keys.BACKSPACE]
        out.append(ch)
    return out


def typing_events(text: str, rng, start_s=1.0, gap_s=(0.12, 0.3), hold_s=(0.06, 0.1),
                  typo_rate=0.0):
    """Key down/up events typing `text` (+ enter at the end), with corrected typos at
    `typo_rate`. Returns (events, end_s)."""
    rows, t = [], start_s
    for ch in with_typos(text, rng, typo_rate) + [keys.ENTER]:
        code = CODE_FOR[ch]
        hold = rng.uniform(*hold_s)
        rows.append((T0_NS + int(t * 1e9), True, code, keys.class_index(code)))
        rows.append((T0_NS + int((t + hold) * 1e9), False, code, keys.class_index(code)))
        t += rng.uniform(*gap_s)
    rows.sort(key=lambda r: r[0])
    return np.array(rows, dtype=keys.EVENT_DTYPE), t + 1.0


def transient(label_idx: int, lab: str, n: int, rate: float, amp_g: float) -> np.ndarray:
    """(n, 3) damped ring for one key class."""
    t = np.arange(n) / rate
    freq = 40.0 + 9.0 * label_idx
    ring = np.exp(-t / 0.015) * np.sin(2 * np.pi * freq * t)
    side = {"L": 1.0, "R": -1.0, "T": 0.0}[keys.hand(lab)]
    mix = np.array([side, 0.5 + 0.02 * label_idx, 1.0])
    return amp_g * ring[:, None] * mix[None, :]


def make_imu(events, end_s, rate=800.0, noise_g=0.001, amp_g=0.02, latency_s=0.004, rng=None):
    """IMU records (imu.RECORD_DTYPE) for `end_s` seconds with transients at key-downs."""
    rng = rng or np.random.default_rng(0)
    n = int(end_s * rate)
    g = rng.normal(0.0, noise_g, (n, 3))
    g[:, 2] -= 1.0
    ring_n = int(0.08 * rate)
    for e in keys.keydowns(events):
        lab = keys.CLASSES[e["label"]]
        i = int(round(((int(e["t_ns"]) - T0_NS) / 1e9 + latency_s) * rate))
        seg = transient(int(e["label"]), lab, min(ring_n, n - i), rate, amp_g)
        g[i:i + len(seg)] += seg
    jitter = rng.normal(0.0, 0.05e-3, n)
    t_ns = T0_NS + ((np.arange(n) / rate + jitter) * 1e9).astype(np.int64)
    rec = np.zeros(n, dtype=imu.RECORD_DTYPE)
    rec["t_ns"] = np.maximum.accumulate(t_ns)
    q = np.round(g * imu.SCALE).astype(np.int32)
    rec["x"], rec["y"], rec["z"] = q[:, 0], q[:, 1], q[:, 2]
    return rec


def make_session(text: str = "the quick brown fox jumps over the lazy dog.", seed=0, **imu_kw):
    rng = np.random.default_rng(seed)
    events, end_s = typing_events(text, rng)
    return make_imu(events, end_s, rng=rng, **imu_kw), events


def write_synth_session(root: Path, typist="synth", session_id="s0", text=None, seed=0,
                        surface="desk", shield="none", **imu_kw) -> Path:
    rec, events = make_session(text or "the quick brown fox jumps over the lazy dog.",
                               seed=seed, **imu_kw)
    meta = {"typist": typist, "surface": surface, "shield": shield, "corpus": "synthetic",
            "synthetic": True, "dataset_version": dataset.VERSION}
    d = dataset.session_dir(typist, session_id, root=root)
    return dataset.write_session(d, rec, events, meta)


def alias(f_hz: float, rate: float) -> float:
    return abs(((f_hz + rate / 2) % rate) - rate / 2)


def make_sweep(rate=800.0, steps=12, tone_s=0.25, gap_s=0.35, noise_g=0.001, seed=0):
    """Fake IMU while a stepped sweep plays: each tone shows up at its aliased frequency,
    weaker as frequency rises. Returns (records, sweep rows)."""
    from keytremor import sweep

    rng = np.random.default_rng(seed)
    freqs = sweep.frequencies(steps=steps)
    end_s = 1.0 + steps * (tone_s + gap_s) + 0.5
    rec = make_imu(np.zeros(0, dtype=keys.EVENT_DTYPE), end_s, rate, noise_g, rng=rng)
    t = (rec["t_ns"].astype(np.int64) - T0_NS) / 1e9
    z = rec["z"].astype(np.float64)
    rows = []
    for i, f in enumerate(freqs):
        a = 1.0 + i * (tone_s + gap_s)
        on = (t >= a) & (t < a + tone_s)
        amp = 0.01 * np.sqrt(100.0 / f)
        z[on] += amp * imu.SCALE * np.sin(2 * np.pi * alias(f, rate) * t[on])
        rows.append({"t_ns": T0_NS + int(a * 1e9), "f_hz": round(float(f), 2),
                     "d_ms": tone_s * 1000, "ok": True})
    rec["z"] = np.round(z).astype(np.int32)
    return rec, rows


def write_phase0_sessions(root: Path, typing_text: str | None = None) -> dict:
    """Rest, sweep, isolated and typing synthetic sessions + an unprivileged capture file."""
    from keytremor import corpus, sweep

    base = {"typist": "synth", "surface": "desk", "shield": "none", "synthetic": True,
            "dataset_version": dataset.VERSION, "os": "synthetic", "machine": "synthetic"}
    rng = np.random.default_rng(7)
    out = {}
    rest = make_imu(np.zeros(0, dtype=keys.EVENT_DTYPE), 20.0, rng=rng)
    out["rest"] = dataset.write_session(dataset.session_dir("synth", "rest", root=root), rest,
                                        np.zeros(0, dtype=keys.EVENT_DTYPE), {**base, "note": "rest"})
    rec, rows = make_sweep()
    out["sweep"] = dataset.write_session(dataset.session_dir("synth", "sweep", root=root), rec,
                                         np.zeros(0, dtype=keys.EVENT_DTYPE), {**base, "note": "sweep"})
    sweep.write(out["sweep"] / "sweep.csv", rows)
    ev, end_s = typing_events("ffffffffff", rng, gap_s=(2.0, 3.0))
    out["isolated"] = dataset.write_session(dataset.session_dir("synth", "isolated", root=root),
                                            make_imu(ev, end_s, rng=rng), ev, {**base, "note": "isolated"})
    text = typing_text or corpus.load()[:900]
    ev, end_s = typing_events(text, rng, typo_rate=0.05)
    out["typing"] = dataset.write_session(dataset.session_dir("synth", "typing", root=root),
                                          make_imu(ev, end_s, rng=rng), ev,
                                          {**base, "note": "typing", "corpus": "v1"})
    out["nosudo"] = root / "nosudo.bin"
    rest[:1600].tofile(out["nosudo"])
    return out


def write_typing_session(root: Path, typist: str, session_id: str, surface: str, text: str,
                         seed: int, typo_rate: float = 0.05) -> Path:
    """One typing session (with corrected typos) for the attack pipeline."""
    rng = np.random.default_rng(seed)
    ev, end_s = typing_events(text, rng, typo_rate=typo_rate)
    meta = {"typist": typist, "surface": surface, "shield": "none", "corpus": "v1", "synthetic": True,
            "dataset_version": dataset.VERSION, "os": "synthetic", "machine": "synthetic"}
    return dataset.write_session(dataset.session_dir(typist, session_id, root=root),
                                 make_imu(ev, end_s, rng=rng), ev, meta)


def write_attack_sessions(root: Path, chars: int = 300) -> list[Path]:
    """Two typists: t1 on desk ×2 and lap ×1, t2 on desk ×2. Each types a different corpus slice."""
    from keytremor import corpus

    text = corpus.load()
    plan = [("t1", "desk"), ("t1", "desk"), ("t1", "lap"), ("t2", "desk"), ("t2", "desk")]
    return [write_typing_session(root, t, f"s{i}", s, text[i * chars:(i + 1) * chars].strip(), seed=100 + i)
            for i, (t, s) in enumerate(plan)]
