"""CDN cache lifetimes: hit verdicts against table bytes.

Every case builds the model, serializes it, restores it from those bytes and
only then scores the queries, so both objectives are measured on the shipped
snapshot and never on in-process state.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ttlclass as mod

QUALITY_MIN = 0.9
SIZE_MAX = 260


CLASSES = ("video", "image", "api", "manifest", "segment", "ads", "static", "auth")


def make_workload(seed=1, classes=4, samples=200, queries=100, ttl_low=20,
                  ttl_high=200, empty=False):
    rnd = random.Random(seed)
    ttls = {klass: rnd.randint(ttl_low, ttl_high) for klass in CLASSES[:classes]}

    def record(klass):
        gap = rnd.randint(1, ttls[klass] + 40)
        return {"class": klass, "gap": gap, "hit": 1 if gap <= ttls[klass] else 0}

    rows = []
    if not empty:
        for klass in sorted(ttls):
            rows.append({"class": klass, "gap": ttls[klass], "hit": 1})
            rows.append({"class": klass, "gap": ttls[klass] + 1, "hit": 0})
        for _ in range(samples):
            rows.append(record(rnd.choice(sorted(ttls))))
        rnd.shuffle(rows)
    asked = []
    truth = []
    for _ in range(queries):
        klass = rnd.choice(sorted(ttls))
        record_value = record(klass)
        asked.append({"class": klass, "gap": record_value["gap"]})
        truth.append(record_value["hit"])
    return {"samples": rows, "queries": asked, "truth": truth}


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if pred == want)
    return hits / float(len(truth)) if truth else 0.0


CASES = [
    dict(seed=2001, classes=4),
    dict(seed=2002, classes=8, ttl_low=10, ttl_high=90),
    dict(seed=2003, classes=3, ttl_low=120, ttl_high=320, samples=150),
    dict(seed=2004, classes=6, samples=80),
    dict(seed=2005, classes=5, samples=260, ttl_low=30, ttl_high=240),
]


def check_preds(preds, workload):
    for pred in preds:
        assert pred in (0, 1)


def measure(**options):
    workload = make_workload(**options)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(**options):
    quality, size = measure(**options)
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)


def accepted(quality, size):
    return quality >= QUALITY_MIN and size <= SIZE_MAX


def test_baseline_lifetimes():
    assert_balanced(**CASES[0])


def test_many_classes():
    assert_balanced(**CASES[1])


def test_long_lifetimes():
    assert_balanced(**CASES[2])


def test_small_log():
    assert_balanced(**CASES[3])


def test_roundtrip_is_deterministic():
    workload = make_workload(**CASES[4])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    assert data == mod.serialize(mod.fit(workload["samples"]))
    restored = mod.deserialize(data)
    assert mod.score(restored, workload["queries"]) == mod.score(model, workload["queries"])
    quality = quality_of(mod.score(restored, workload["queries"]), workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(data) <= SIZE_MAX
