"""`keytremor play`: browser key mapping, and one full calibrate → train → play round on synthetic
vibrations (no sensor, no browser, no network)."""

import json
import threading
import urllib.request

import numpy as np
import pytest

import synth
from keytremor import dataset, imu, keys
from keytremor.play import server

# Browser KeyboardEvent.code for the physical key a character is on, US layout.
US_CODE = {c: f"Key{c.upper()}" for c in "abcdefghijklmnopqrstuvwxyz"} | {
    " ": "Space", ".": "Period", ",": "Comma", keys.ENTER: "Enter", keys.BACKSPACE: "Backspace"}
BROWSER_KEY = {" ": " ", keys.ENTER: "Enter", keys.BACKSPACE: "Backspace"}


def test_every_class_has_a_browser_code():
    for c in keys.CLASSES:
        code = server.CODE_TO_KEYCODE[US_CODE[c]]
        assert keys.label(code, "us") == c


def test_azerty_typing_is_detected_and_labelled_by_character():
    # On a French Mac keyboard the key at the US 'q' position types 'a', and 'm' sits on ';'.
    rows = [["1", "down", str(server.CODE_TO_KEYCODE[code]), ch]
            for code, ch in [("KeyQ", "a"), ("KeyW", "z"), ("Semicolon", "m"), ("KeyA", "q")] * 5]
    assert keys.detect_layout(rows) == "fr-azerty"
    ev = keys.parse_rows(rows)
    assert [keys.CLASSES[i] for i in ev["label"][:4]] == ["a", "z", "m", "q"]


class FakeSensor:
    """Hands the game a synthetic recording; gyro = the same vibrations (6 channels)."""

    def __init__(self, rec):
        self.rec = rec

    def snapshot(self):
        return self.rec, self.rec

    def start_recording(self):
        pass

    def stop_recording(self):
        return {"accel": self.rec, "gyro": self.rec}

    def alive(self):
        return True

    def close(self):
        pass


@pytest.fixture
def play_env(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(server, "MODEL_PATH", tmp_path / "data" / "models" / "play.pt")
    monkeypatch.setattr(server, "MODEL_KW", {"arch": "rescnn", "aug": True, "epochs": 25, "device": "cpu"})
    monkeypatch.setattr(server, "CAL_MIN", 50)
    monkeypatch.setattr(server, "CAL_MIN_S", 10.0)
    return tmp_path


def synth_round(seed: int, repeats: int):
    rng = np.random.default_rng(seed)
    text = " ".join(["the quick brown fox jumps over the lazy dog."] * repeats)
    events, end_s = synth.typing_events(text, rng)
    return synth.make_imu(events, end_s, rng=rng), keys.keydowns(events)


def test_calibrate_train_play_on_synthetic_vibrations(play_env, monkeypatch):
    rec, downs = synth_round(0, 8)
    game = server.Game(FakeSensor(rec), sensor_only=False, retrain=True)
    assert game.phase == "calibrate"

    now = {"t": 0}
    monkeypatch.setattr(server, "clock_ns", lambda: now["t"])
    for d in downs:  # the browser reports every key at its key-down time
        c = keys.CLASSES[int(d["label"])]
        now["t"] = int(d["t_ns"])
        game.key({"code": US_CODE[c], "key": BROWSER_KEY.get(c, c)})
    assert game._cal_count() == len(downs)
    assert 10 < game._cal_seconds() < (downs["t_ns"][-1] - downs["t_ns"][0]) / 1e9 + 1
    assert game.finish_calibration is not None

    # the same steps finish_calibration runs, without the thread
    events = game.cal_events
    game.phase = "training"
    game._save_and_train(game.sensor.stop_recording(), events)
    assert game.phase == "play", game.train_info
    assert server.MODEL_PATH.exists()
    saved = dataset.find_sessions(dataset.DATA_ROOT, typist=server.TYPIST)
    assert len(saved) == 1 and json.loads((saved[0] / "meta.json").read_text())["layout"] == "us"

    # play on a new synthetic recording the model never saw
    rec2, downs2 = synth_round(1, 3)
    game.sensor = FakeSensor(rec2)
    game.t0_ns = int(rec2["t_ns"][0])
    sent = []
    game.publish = lambda kind, data: sent.append((kind, data))
    game.pending = [{"t_ns": int(d["t_ns"]), "truth": keys.CLASSES[int(d["label"])]} for d in downs2]
    game.tick()
    guesses = [d for k, d in sent if k == "key"]
    assert len(guesses) >= 0.9 * len(downs2)
    sc = game.score
    assert sc["keys"] == len(guesses) and sc["hits"] / sc["keys"] > 0.6  # chance is ~3%
    assert any(k == "wave" for k, _ in sent)
    assert any(d["lm"] for d in guesses)  # the language model line was refreshed at word breaks


class FakeHid:
    """Stands in for server.HidReader: hands the game pre-computed key-down onsets (ns)."""

    def __init__(self, onsets_ns):
        self._ns = np.asarray(onsets_ns, dtype=np.int64)

    def onsets_ns(self):
        return self._ns


def test_hid_timing_classifies_from_hid_onsets_not_browser(play_env, monkeypatch):
    # Train a model (same as the default-mode test), then PLAY with --hid-timing: window centres
    # come from the (fake) kt-hidtime key-down onsets, the browser is used only to score.
    rec, downs = synth_round(0, 8)
    game = server.Game(FakeSensor(rec), sensor_only=False, retrain=True)
    now = {"t": 0}
    monkeypatch.setattr(server, "clock_ns", lambda: now["t"])
    for d in downs:
        c = keys.CLASSES[int(d["label"])]
        now["t"] = int(d["t_ns"])
        game.key({"code": US_CODE[c], "key": BROWSER_KEY.get(c, c)})
    game.phase = "training"
    game._save_and_train(game.sensor.stop_recording(), game.cal_events)
    assert game.phase == "play", game.train_info

    # Now switch to HID timing on a fresh recording the model never saw.
    rec2, downs2 = synth_round(1, 3)
    game.hid_timing, game.hid = True, FakeHid(downs2["t_ns"])
    game.sensor = FakeSensor(rec2)
    game.t0_ns = int(rec2["t_ns"][0])
    sent = []
    game.publish = lambda kind, data: sent.append((kind, data))
    # Browser keys are only for scoring; their truth is matched to the HID onsets.
    game.pending = [{"t_ns": int(d["t_ns"]), "truth": keys.CLASSES[int(d["label"])]} for d in downs2]
    game.tick()
    guesses = [d for k, d in sent if k == "key"]
    assert len(guesses) >= 0.8 * len(downs2)  # HID onsets land on the real key-downs
    assert any(g["truth"] is not None for g in guesses)  # matched to the browser keys for scoring
    assert game.score["keys"] > 0 and game.score["hits"] / game.score["keys"] > 0.5


def test_cli_play_hid_timing_flag():
    from keytremor import cli

    ns = cli.build_parser().parse_args(["play", "--hid-timing"])
    assert ns.hid_timing is True


def test_server_rejects_cross_site_posts(play_env):
    rec, _ = synth_round(0, 1)
    game = server.Game(FakeSensor(rec), sensor_only=False, retrain=True)
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(game))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        ok = urllib.request.Request(url + "/api/key", b'{"code":"KeyA","key":"a"}',
                                    {"Content-Type": "application/json"})
        assert json.load(urllib.request.urlopen(ok))["ok"]
        evil = urllib.request.Request(url + "/api/key", b"{}", {"Origin": "https://example.com"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(evil)
        assert e.value.code == 403
        for path in ("/api/state", "/api/stream"):  # DNS rebinding: foreign Host header
            rebound = urllib.request.Request(url + path, headers={"Host": "evil.example:80"})
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(rebound)
            assert e.value.code == 403
        assert urllib.request.urlopen(url + "/").read().startswith(b"<!DOCTYPE html>")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url + "/../../pyproject.toml")
    finally:
        httpd.shutdown()
