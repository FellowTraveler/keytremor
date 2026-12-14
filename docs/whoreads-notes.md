# whoreads: investigation notes

Goal: list every process that has the Apple Silicon motion sensor (SPU accelerometer) open, without root.

Tested on a MacBook Air M5 running macOS 26.6.2, as uid 501 with no sudo and no TCC grants.

## What is visible without root

`ioreg -l -w0 -r -c AppleSPUHIDDevice` works unprivileged and prints the whole subtree of every SPU HID device. The output includes the user clients and their `IOUserClientCreator` property:

```
+-o AppleSPUHIDDevice  <class AppleSPUHIDDevice, id 0x100000a7d, ...>
  |   "PrimaryUsage" = 3
  +-o IOHIDInterface ...
  | +-o AppleSPUHIDDriver ...
  |   +-o IOHIDEventServiceUserClient ...
  |         "IOUserClientCreator" = "pid 410, WindowServer"
  +-o IOHIDLibUserClient  <class IOHIDLibUserClient, id 0x100105eb9, ...>
        "IOUserClientCreator" = "pid 34902, kt-imu"
```

- The device is identified by `PrimaryUsagePage` 0xFF00 (65280) and `PrimaryUsage`: 3 is the accelerometer and 9 is the gyro. These are the two usages `kt-imu` uses. Other SPU usages (1, 4, 5, 138, 255) are listed under `--all` by number only. We did not guess what they are.
- A process that opens the device with `IOHIDDeviceOpen`, which is how `kt-imu` reads it, shows up as an `IOHIDLibUserClient` directly under the `AppleSPUHIDDevice`. Its creator pid and name are readable as uid 501.
- `IOUserClientCrossEndianCompatible` and the other user-client properties add nothing useful here. `IOUserClientCreator` is the only one that names the owner.

## Verified

- A live check with `keytremor whoreads --watch --interval 0.5` while `bin/kt-imu --seconds 2` ran unprivileged: the client was reported `OPENED` with its pid within one poll, then `closed` after it exited.
- Baseline on this machine, with nothing else reading: on accel and gyro, only `WindowServer` holds an `IOHIDEventServiceUserClient` (the HID event system).
- Other SPU devices, all shown under `--all`, have these clients:
  - `locationd` holds an `AppleSPUHIDDriverUserClient` on usage 1.
  - `audioanalyticsd` holds an `IOHIDLibUserClient` on usage 138.
  - `WindowServer` holds clients on most of them.

`WindowServer` and `locationd` are tagged `system`. Every other process is tagged `OTHER`, and `--notify` only raises notifications for `OTHER`.

## What is not possible, or is limited

- **Readers that go through the HID event system are not attributable.** A process using `IOHIDEventSystemClient` gets its events through `WindowServer`'s `IOHIDEventServiceUserClient`, so it creates no user client of its own on the device. `ioreg` cannot tell which client process is subscribed. We did not test whether accelerometer events actually reach event-system clients on this OS.
- **Polling, not events.** `--watch` polls `ioreg` (default every 2 s). A reader that opens and closes between two polls is missed. An IOKit interest notification on user-client creation is not available for these nodes (`!registered`), so polling is the only unprivileged option we found.
- **Names come from the kernel.** The process name is the kernel's short command name, as written in `IOUserClientCreator`. It can be truncated or spoofed by renaming a binary, so the pid is the reliable part. The `system` tag is a name match, not a code-signature check.
- **No root path was tested**, because workers have no sudo. Root is not needed for the unprivileged view above. Whether root exposes more (for example, readers that go through the event system) is unverified.

## Usage

```
keytremor whoreads                 # accel/gyro clients, table
keytremor whoreads --all --json    # every SPU device, JSON
keytremor whoreads --watch [--interval S] [--notify]
```
