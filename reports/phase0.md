# Phase 0: feasibility report

## Gate verdict

| check | result |
|---|---|
| IMU OK (streams, ≥ 100 Hz) | yes |
| motor OK (every sweep tone accepted) | yes |
| crosstalk overlap with keystroke bands | partial (1/40 sweep tones raise any IMU band ≥ 6 dB over rest) |
| **jamming viable** | **no** |
| attack signal above chance | yes |

Rules: crosstalk is *yes* if some overlap band has motor excess within 3 dB of the keystroke excess, *partial* if overlap bands exist but the motor is weaker, *no* if there is no overlap band. Jamming is viable only on *yes*. Attack signal: best per-key balanced accuracy ≥ 2× uniform chance, or hand accuracy ≥ chance + 5 points.

Next steps:

- Phase 1 (attack pipeline): go. The typing session carries per-key and hand information above chance.
- Phase 2 jamming: per the spec, jamming cannot mask keystrokes on this machine (the motor's energy in the IMU is far below a keystroke's, or absent). Move the effort to the alternative defenses (Phase 3: `whoreads`, `leakcheck`, physical damping). Optionally keep one jamming mode as a measured negative result, so the README can show it.
- Owner (O2): confirm or override this verdict, and decide whether any jamming mode stays in scope.

Generated 2026-11-24T20:15:56+00:00 by `scripts/report_phase0.py` from `results/phase0.json`.
Machine: Mac17,3, macOS 26.6.2. Sessions: rest=`owner/p0-20261124-210125-rest`, sweep=`owner/p0-20261124-210125-sweep`, isolated=`owner/p0-20261124-210125-isolated`, typing=`owner/p0-20261124-210125-typing`.

## 1. IMU stream

| metric | value |
|---|---|
| sample rate | 801.1 Hz |
| sample interval median / p99 / max | 1.192 / 1.893 / 30.276 ms |
| noise floor at rest, std x / y / z | 0.559 / 0.459 / 0.601 mg |
| sudo required | no (unprivileged 2 s capture got 1605 samples) |

## 2–3. Motor sweep and crosstalk

40/40 sweep tones were accepted by the motor (through the safety governor).
Isolated keystrokes: median peak SNR 26.2 dB over the rest floor (min 21.9 dB, n=26).

![spectrogram](img/phase0_spectrogram.png)

![crosstalk](img/phase0_crosstalk.png)

![spectra](img/phase0_spectra.png)

| IMU band (Hz) | keystroke excess (dB) | motor excess (dB) | motor tones reaching it (Hz) |
|---|---|---|---|
| 100–163 | 23.0 | 7.9 | 3012 |
| 263–288 | 23.9 | 6.5 | 3012 |
| 313–338 | 20.0 | 6.9 | 3012 |

## 4. Typing session

| metric | value |
|---|---|
| keystroke detection precision / recall / F1 (blocked CV) | 77.1% / 82.2% / 79.6% (n=2945) |
| detection latency (median, detection − key-down) | -8.2 ms |
| ↳ negative latency | the chassis moves before the key-down event: the finger lands and the keycap travels before the switch registers |
| kNN per-key top-1 / balanced (30 of 31 classes present, 5 time-blocked folds) | 12.4% / 6.6% (n=2945) |
| linear model on raw waveform, top-1 / balanced | 26.4% / 11.9% |
| chance: majority class / uniform | 16.0% / 3.3% |
| left vs right hand, kNN / linear | 73.2% / 84.0% (chance 57.2%, n=2474) |

Top-1 is dominated by the most common key (space); balanced accuracy (mean per-class recall) is the fairer number against uniform chance. Both models are fixed in advance; nothing was tuned on these folds.

Detector setting chosen per fold on the other 4 time blocks (by F1): k=2/50 ms, k=2/50 ms, k=2/50 ms, k=2/30 ms, k=2/30 ms.

Operating curve on the whole session (for reading, not for the headline):

| k (×MAD) | refractory (ms) | precision | recall | F1 |
|---|---|---|---|---|
| 1 | 30 | 62.9% | 92.5% | 74.9% |
| 1 | 50 | 68.1% | 87.9% | 76.7% |
| 1 | 80 | 77.8% | 77.7% | 77.8% |
| 1.5 | 30 | 68.9% | 88.7% | 77.6% |
| 1.5 | 50 | 72.6% | 84.3% | 78.0% |
| 1.5 | 80 | 81.5% | 73.5% | 77.3% |
| 2 | 30 | 75.6% | 84.3% | 79.8% |
| 2 | 50 | 78.5% | 80.9% | 79.7% |
| 2 | 80 | 86.2% | 71.1% | 77.9% |
| 3 | 30 | 88.2% | 67.0% | 76.1% |
| 3 | 50 | 89.3% | 65.7% | 75.7% |
| 3 | 80 | 93.0% | 58.6% | 71.9% |
| 4 | 30 | 93.3% | 50.3% | 65.4% |
| 4 | 50 | 94.0% | 49.8% | 65.1% |
| 4 | 80 | 95.2% | 45.4% | 61.5% |
| 6 | 30 | 95.4% | 29.6% | 45.2% |
| 6 | 50 | 95.9% | 29.6% | 45.2% |
| 6 | 80 | 96.1% | 28.7% | 44.2% |

## 5. Typing errors and corrections

Each key-down is replayed like a text field and compared with the prompt (`keytremor/edits.py`). Labels are always the key physically pressed.

| metric | value |
|---|---|
| physical keystrokes (auto-repeats excluded) | 2988 (0 auto-repeats) |
| backspace presses | 83 |
| mistakes corrected (typed wrong, then erased) | 66 |
| right characters erased along with a correction | 17 |
| mistakes left uncorrected | 10 |
| error rate (corrected + uncorrected) / uncorrected | 2.7% / 0.4% |
| lines where the replay can't be trusted (arrows, word-delete, paste) | 0 of 49 |
| attack sees backspace: recall / precision | 9.6% / 21.6% (n=83) |

kNN per-key top-1 by keystroke type:

| keystroke type | n | top-1 |
|---|---|---|
| ok | 2722 | 12.6% |
| typo | 10 | 0.0% |
| fixed | 64 | 12.5% |
| erased | 17 | 23.5% |
| backspace | 83 | 9.6% |
| enter | 49 | 4.1% |
