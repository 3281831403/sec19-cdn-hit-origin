"""CDN cache lifetime table (initial implementation).

For every class the trainer collects the gaps that were still answered from the
edge cache and stores the mean gap as the class lifetime, next to the full gap
tally so operators can review the class profile.  A mean is a compact summary
that tolerates a few unusual accesses.
"""

import json

MAGIC = b"TC2"
DEFAULT_TTL = 60


def fit(samples):
    gaps = {}
    for item in samples:
        if int(item["hit"]):
            tally = gaps.setdefault(str(item["class"]), {})
            gap = int(item["gap"])
            tally[gap] = tally.get(gap, 0) + 1
    table = []
    for klass in sorted(gaps):
        tally = gaps[klass]
        total = sum(gap * seen for gap, seen in tally.items())
        count = sum(tally.values())
        table.append({"class": klass, "ttl": total // count, "gaps": tally,
                      "samples": count, "lowest": min(tally), "highest": max(tally),
                      "review": "class-profile"})
    return {"table": table}


def score(model, queries):
    ttl = {row["class"]: int(row["ttl"]) for row in model.get("table", [])}
    return [1 if int(query["gap"]) <= ttl.get(str(query["class"]), DEFAULT_TTL) else 0
            for query in queries]


def serialize(model):
    return MAGIC + json.dumps(model, sort_keys=True).encode("utf-8")


def deserialize(data):
    return json.loads(data[3:].decode("utf-8"))
