# keytremor

[![test](https://github.com/ds-kimi/keytremor/actions/workflows/test.yml/badge.svg)](https://github.com/ds-kimi/keytremor/actions/workflows/test.yml)

**Your MacBook can feel what you type.**

Every keystroke shakes the laptop a tiny bit. Apple Silicon MacBooks have a motion sensor inside (an accelerometer and a gyroscope) that any app can read, with no permission prompt and no indicator. keytremor trains a small neural network on those vibrations and reads your typing back from them. No microphone. No camera. No keylogger.

![keytremor reading keystrokes from a MacBook's motion sensor in real time](docs/media/demo.gif)

> The red line is the laptop's motion sensor, live. Each spike is one keystroke, and the tag above it is the letter the model read from that spike's 130 ms of vibration. This clip replays a real typing session the model never trained on: it read the Declaration of Independence back as *"that they are endowed by their creator with"*.

| | |
|---|---|
| **87.9%** | of characters recovered from vibrations, on typing sessions the model never saw, when the keyboard says *when* each key went down. From the sensor alone: **39%** ([why](#what-these-numbers-assume)) |
| **68%** | of keys guessed right on the first try. Guessing blindly gets **3%** (31 keys) |
| **0** | permission prompts to read the sensor. A normal app reads it **800 times a second** |
| **3 min** | of your typing unlocks the game. 15 minutes reads you much better |

## The 30-second version

1. Pressing a key flexes and twists the laptop's body by a few hundredths of a g.
2. The motion sensor inside the MacBook records that at 800 Hz. On macOS 26 any app can read it: no root, no prompt, nothing in Privacy settings.
3. Each key sits at a different spot on the chassis, so each key twists the laptop a little differently. The gyroscope picks up the twist; the accelerometer picks up the tap.
4. A small residual neural network learns what each of your keys feels like from a few minutes of your typing.
5. After that, it guesses each new key from its 130 ms of vibration. A language model then turns the guesses into words.

## Try it

You need an Apple Silicon MacBook, Python 3.11+ and the Xcode command line tools (`xcode-select --install`). Tested on a MacBook Air M5 with macOS 26.6.2; M1 to M4 are untested, please report. Apple's `/usr/bin/python3` is 3.9: if `make` complains, `brew install python@3.12` and use `make PY=python3.12 venv helpers`.

```bash
git clone https://github.com/ds-kimi/keytremor && cd keytremor
make venv helpers
.venv/bin/keytremor play
```

Your browser opens the game:

1. **Teach it**: type the sentences on screen, mistakes and all. 3 minutes unlocks the game; **15 minutes is recommended**, because the model improves a lot with more of your typing (the full evaluation above used about 1,200 keystrokes per session, 7 sessions).
2. **It learns** (about 10 seconds on the Mac's GPU).
3. **Play**: type anything. Your keys appear on top, the sensor's guesses below, in white when right and red when wrong. The big number is how much of your typing it is reading.

Expect less than the evaluation numbers after a short teaching round: they come from about 30 minutes of recorded typing (7 sessions). "Teach it more" adds another round, and every round you type is kept and used.

Everything runs on your Mac. Nothing is uploaded, and your recordings stay in `data/` (gitignored; see [Privacy](#privacy)). The game needs no permission at all: it gets key timing from the browser page. In the default mode the game uses your keyboard only to know *when* a key went down, so the display lines up; *which* key it was comes from the motion sensor alone. `keytremor play --sensor-only` finds the keystrokes from the vibrations too (harder: it misses some).

![The game: what you typed on top, what the motion sensor read below, the score on the right](docs/media/hero.png)

## How well it works

One typist, one MacBook Air M5, 17,458 labelled keystrokes over 12 short sessions on a desk, a lap and a towel. **Every number is measured on whole sessions the model never trained on** (leave one session out): a different surface and posture from the training sessions. The table below uses the 7 sessions that also recorded the gyroscope (8,212 keystrokes: 4 lap, 2 desk, 1 towel, all recorded in one sitting of about an hour). Cross-day performance has not been measured yet.

| sensor channels | right key, 1st guess | in top 3 | characters after the language model |
|---|---|---|---|
| accelerometer only | 38.4% | 63.9% | 55.4% |
| **accelerometer + gyroscope** | **67.9%** | **88.3%** | **87.9%** |
| guessing blindly | 3.2% | 9.7% | |

Same folds, same model (a residual CNN, the architecture that nested model selection picked most often on the 12 accelerometer-only sessions), same seeds for both rows. Nested selection itself on all 12 sessions, accelerometer only, scores 33.4% right key and 41.9% characters.

### What these numbers assume

Read them as "how well the vibration identifies a keystroke", not as a finished end-to-end keylogger:

- **Keystroke timing comes from the keyboard.** Each 130 ms window is cut at the real key-down time, so no keystroke is missed and none is invented. Finding keystrokes from the sensor alone works but is imperfect: precision 75%, recall 76% (F1 0.76) over all 12 sessions.
- **From the sensor alone, end to end, it reads 39.1% of characters** (31.8% to 48.1% per session; 13.5% of words), on the same 42 lines where the keyboard-timed pipeline reads 87.9%. Keystrokes are found by the vibration detector, with its setting and timing offset tuned on the training sessions only. On keystrokes it does find, the right key comes first 58.0% of the time (70.2% with keyboard timing on the same keys): a few milliseconds of timing error cost about 12 points, and missed or extra keystrokes break the language model. Text is still grouped into lines by when each prompt was shown. Details: [`results/sensor_only.json`](results/sensor_only.json), [`scripts/sensor_only.py`](scripts/sensor_only.py). Better onset detection is the open problem.
- **With keyboard timing, the language model knows how many keys were pressed and where each line ended** (Enter is cut at the real key). It is not told where the spaces are: it decodes those itself, and backspaces too.
- **The 87.9% is from 42 prose lines (about 2,400 characters)**: small. Per-surface right-key rates with the gyroscope: desk 70.8%, lap 70.0%, towel 53.5%.

**Is the gyroscope gain real?** It is large (+29.5 points), so it was audited for leakage ([`results/gyro_audit.json`](results/gyro_audit.json), [`scripts/gyro_audit.py`](scripts/gyro_audit.py)):

| control | right key, 1st guess |
|---|---|
| gyroscope only, no accelerometer | 66.6% |
| gyroscope moved 7.3 s out of line with the keys | 35.2% (gain gone) |
| gyroscope shuffled between keystrokes of the same session | 35.0% (gain gone) |

The gyroscope's gain disappears the moment it stops lining up with the keystrokes, so it comes from the keystrokes themselves, not from a timing or session artefact. (The gain is largest on a desk, +48 points, and smallest on a lap, +21.) The gyroscope is simply the better sensor here: the chassis *twists* differently for every key position.

Easier setting, for comparison with papers that split keystrokes at random (so the test session is also in training): **94.0%** of characters recovered. Never the headline.

Full report with confusion matrices, learning curves and per-surface numbers: [`reports/attack.md`](reports/attack.md).

## What is in here

| command | what it does |
|---|---|
| `keytremor play` | the browser game above |
| `keytremor record` | record the sensor and your keystrokes while you type prompts (for research; needs Input Monitoring) |
| `keytremor eval` | the full evaluation: kNN, CNNs, gradient boosting, nested model selection by session |
| `keytremor live` | the same decoder as a terminal app |
| `keytremor whoreads` | **defense:** list every process that has the motion sensor open, no root needed |
| `keytremor shield` | **defense (experimental):** jam the sensor by buzzing the trackpad's haptic motor while you type |
| `keytremor leakcheck` | how much your setup leaks (needs Input Monitoring) |

The sensor and keyboard are read by three small Swift helpers in `swift/` (`make helpers`). They stamp everything with the same clock, `mach_absolute_time`, so vibrations and keys line up to the millisecond. The machine learning is Python (PyTorch, scikit-learn).

The haptic jamming modes (noise, burst, decoy, sync) are implemented and safety-governed (strength capped, at most 50% duty cycle, kill switch: `keytremor stop`), but **not yet measured** against an attacker who retrains with the jamming on. Treat them as a starting point, not as protection.

## Threat model and limits

- The attacker is ordinary code running as you: an app, a script, a package dependency. On macOS 26.6.2 that is enough to read both motion sensors.
- It needs labelled typing from the same person on the same laptop to train on. Whether one person's model reads another person's typing is not measured yet (one typist so far).
- Numbers are from one MacBook Air M5 on macOS 26.6.2. Other models and macOS versions may differ; please open an issue with yours (include the output of `bin/kt-imu --probe`).
- This is research: the attack was published by [BRUTUS](https://arxiv.org/abs/2609.21569) without code. keytremor is an independent, open implementation so the risk and the defenses can be measured in the open. See [`docs/disclosure.md`](docs/disclosure.md).

**Only run it on your own typing, on your own Mac.** Reading what someone else types without their consent is illegal in most countries. See [Legal](#legal).

## Privacy

keytremor is a keystroke-inference tool, so be clear about what it stores:

- `play` saves your teaching rounds in `data/me/play-*/`: the sensor trace **and the characters you typed** (`keys.csv`).
- `record` and `leakcheck --keep` save the same in `data/<typist>/<session>/`. They use a system-wide keyboard tap (Input Monitoring permission), so **keys typed in other apps during a recording are saved too**. Password fields are protected by macOS secure input.
- The shield writes logs to `~/.keytremor/`; the `sync` mode log holds keystroke timings, not characters.

Delete everything with `rm -rf data/ ~/.keytremor/`. Nothing leaves your Mac.

## Legal

keytremor is non-commercial security research, published so a known side channel can be measured and defended against. It is for your own typing on hardware you own or are authorized to test. You are responsible for how you use it and for following the law where you are. It comes with no warranty and no support, and `shield` drives the trackpad motor at your own risk. It is an independent project, not affiliated with or endorsed by Apple Inc.; Apple, MacBook and macOS are trademarks of Apple Inc.

Full text: [DISCLAIMER.md](DISCLAIMER.md). Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Credits

- BRUTUS, "Et Tu, MacBook?" ([arXiv:2609.21569](https://arxiv.org/abs/2609.21569)), for describing the attack.
- [olvvier/apple-silicon-accelerometer](https://github.com/olvvier/apple-silicon-accelerometer) and [taigrr/apple-silicon-accelerometer](https://github.com/taigrr/apple-silicon-accelerometer) (MIT) for the sensor's device and report layout.
- [os6/nospeaker](https://github.com/os6/nospeaker) (MIT) for driving the trackpad's haptic motor.
- The language model's word list comes from public-domain Project Gutenberg books ([`corpus/README.md`](corpus/README.md)).

## Star history

[![Star History Chart](https://api.star-history.com/svg?repos=ds-kimi/keytremor&type=Date)](https://star-history.com/#ds-kimi/keytremor&Date)

## Cite

```bibtex
@software{keytremor,
  title  = {keytremor: reading keystrokes from a MacBook's motion sensors},
  author = {Kuc, Kimi},
  year   = {2026},
  url    = {https://github.com/ds-kimi/keytremor},
  license = {MIT}
}
```

Made by Kimi Kuc. MIT license, see [LICENSE](LICENSE) and [DISCLAIMER.md](DISCLAIMER.md).
