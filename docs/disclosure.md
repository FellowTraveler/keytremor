# Disclosure notes

## What was found

On a MacBook Air M5 running macOS 26.6.2, an ordinary user process (no root, no privacy prompt) can open the
Apple Silicon SPU accelerometer and gyroscope HID devices and stream them at about 800 Hz
(`reports/phase0.md`). Keystrokes can be inferred from that stream (`reports/attack.md`, `README.md`).

## Prior public work

BRUTUS ("Et Tu, MacBook? Unprivileged Keystroke Inference and Context Profiling via the Built-in IMU Side
Channel", arXiv:2609.21569) published the same unprivileged side channel before this project, without code.
Apple is therefore already aware of it. keytremor is an independent open implementation, so the size of the
risk and the effect of defenses can be measured and reproduced in the open.

## Not tested

- macOS 27.x: not blocked as of macOS 27.3 (build 26C62), tested 2026-12-15 on the same MacBook Air M5: accelerometer and gyroscope still stream at ~800 Hz and `HIDIdleTime` is still readable by an unprivileged process, with no prompt. Results from other systems are welcome as issues.
- Other Mac models than the MacBook Air M5.

## How to report a related issue to Apple

- Apple Security Research: https://security.apple.com, or security@apple.com.
- Include the hardware model, the macOS build, a minimal reader (`swift/kt-imu.swift`) and a reference to BRUTUS.
