import io
import threading
from types import SimpleNamespace

from keytremor import haptic


def test_reply_reader_can_start_after_driver_closes(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYTREMOR_HOME", str(tmp_path))
    child = SimpleNamespace(
        pid=12345,
        stdin=io.StringIO(),
        stdout=io.StringIO('not json\n{"stopped": true}\n'),
        wait=lambda timeout: 0,
    )
    monkeypatch.setattr(haptic.subprocess, "Popen", lambda *args, **kwargs: child)
    monkeypatch.setattr(haptic.signal, "signal", lambda *args: None)
    driver = haptic.HapticDriver()
    read_replies = driver._read_replies
    started, release = threading.Event(), threading.Event()
    errors = []

    def delayed_reader(*args):
        started.set()
        if not release.wait(timeout=5):
            errors.append(TimeoutError("reply reader was not released"))
            return
        try:
            read_replies(*args)
        except Exception as error:
            errors.append(error)

    monkeypatch.setattr(driver, "_read_replies", delayed_reader)
    try:
        driver.start()
        assert started.wait(timeout=5)
        driver.close()
        assert driver.proc is None
    finally:
        release.set()
        if driver._reader is not None:
            driver._reader.join(timeout=5)
        driver.close()

    assert not driver._reader.is_alive()
    assert errors == []
    assert driver.replies == [{"stopped": True}]
