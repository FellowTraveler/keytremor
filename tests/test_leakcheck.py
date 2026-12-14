import synth
from keytremor import corpus, dataset, leakcheck


def test_synthetic_typing_leaks_a_lot(tmp_path):
    text = corpus.load()[:400]
    sess = dataset.load_session(synth.write_typing_session(tmp_path, "t", "a", "desk", text, seed=3))
    r = leakcheck.analyze(sess)
    assert r["detection"]["recall"] > 0.9
    assert r["hand"]["acc"] > r["hand"]["chance"] + 0.2
    assert leakcheck.verdict(r) == "high"
    out = leakcheck.summary(r, sess.meta)
    assert "HIGH LEAK" in out and "Left vs right hand" in out


def base(recall, hand, chance=0.5):
    return {"imu_samples": 1000, "keystrokes": 100, "seconds": 60.0,
            "detection": {"recall": recall, "precision": 0.9, "f1": 0.9},
            "hand": {"acc": hand, "chance": chance, "n": 80},
            "per_key": {"top1": 0.1, "chance": 0.15}}


def test_verdict_rules():
    assert leakcheck.verdict(base(0.9, 0.7)) == "high"
    assert leakcheck.verdict(base(0.3, 0.52)) == "low"
    assert leakcheck.verdict(base(0.9, 0.52)) == "moderate"
    assert leakcheck.verdict({"imu_samples": 0, "detection": None}) == "unreadable"
    assert leakcheck.verdict({"imu_samples": 500, "detection": None}) == "short"


def test_short_or_unreadable_sessions_are_not_scored(tmp_path):
    sess = dataset.load_session(synth.write_synth_session(tmp_path, text="hi there"))
    r = leakcheck.analyze(sess)
    assert r["detection"] is None
    assert "NOT ENOUGH TYPING" in leakcheck.summary(r, sess.meta)


def test_prompts_start_at_the_pangrams():
    lines = corpus.prompts(corpus.load())
    assert "the quick brown fox" in lines[leakcheck.first_line()]
