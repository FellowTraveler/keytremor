import io

from keytremor import jobs


def test_progress_prints_at_end_with_eta():
    out = io.StringIO()
    p = jobs.Progress(3, "fits", every=1e9, out=out)
    p.step()
    p.step()
    assert out.getvalue() == ""  # throttled
    p.step()
    assert "fits 3/3" in out.getvalue() and "ETA 0.0 min" in out.getvalue()
