"""Benchmark for the CDN cache lifetime table."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ttlclass as mod

QUALITY_MIN = 0.90
SIZE_MAX = 260

CLASSES = ("video", "image", "api", "manifest", "segment", "ads", "static")


def build(scale):
    if scale == "small":
        seed, classes, samples, queries, low, high = 981, 3, 120, 80, 20, 120
    else:
        seed, classes, samples, queries, low, high = 982, 7, 300, 120, 40, 260
    rnd = random.Random(seed)
    ttls = {klass: rnd.randint(low, high) for klass in CLASSES[:classes]}

    def record(klass):
        gap = rnd.randint(1, ttls[klass] + 40)
        return {"class": klass, "gap": gap, "hit": 1 if gap <= ttls[klass] else 0}

    rows = []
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
        value = record(klass)
        asked.append({"class": klass, "gap": value["gap"]})
        truth.append(value["hit"])
    return rows, asked, truth


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if pred == want)
    return hits / float(len(truth)) if truth else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    for scale in scales:
        samples, queries, truth = build(scale)
        model = mod.fit(samples)
        data = mod.serialize(model)
        restored = mod.deserialize(data)
        preds = mod.score(restored, queries)
        quality = quality_of(preds, truth)
        status = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
        print("scale=%-5s samples=%-4d queries=%-3d quality=%.4f size=%d "
              "quality_min=%.2f size_max=%d -> %s"
              % (scale, len(samples), len(queries), quality, len(data),
                 QUALITY_MIN, SIZE_MAX, status))


if __name__ == "__main__":
    main()
