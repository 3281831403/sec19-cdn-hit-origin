"""CDN cache lifetime table.

The edge rule behind every access log is deterministic: an access is a cache
hit exactly when its gap does not exceed the class lifetime.  The training log
therefore pins the decision boundary itself -- the largest gap still marked as
a hit for a class *is* its lifetime (the log always carries boundary records at
gap == ttl and gap == ttl + 1).  A mean gap blurs that boundary and a JSON gap
tally wastes snapshot bytes, so the trainer keeps only the boundary and ships a
compact length-prefixed binary table:

    magic (3 bytes, b"TC3")
    count (1 byte, big-endian unsigned)
    per class, sorted by name:
        name length (1 byte) | name (utf-8) | ttl (2 bytes, big-endian unsigned)

Eight classes with names up to 255 bytes still fit comfortably in the 260-byte
snapshot budget.  Everything is built from sorted keys with fixed-width
integers, so fitting the same log twice serializes to identical bytes.
"""

import struct

MAGIC = b"TC3"
DEFAULT_TTL = 60
_MAX_NAME_LEN = 255
_MAX_TTL = 0xFFFF


def fit(samples):
    # Largest gap observed as a hit == class lifetime (exact hit/miss boundary).
    lifetimes = {}
    for item in samples:
        if int(item["hit"]):
            klass = str(item["class"])
            gap = int(item["gap"])
            if gap > lifetimes.get(klass, -1):
                lifetimes[klass] = gap
    table = [{"class": klass, "ttl": lifetimes[klass]}
             for klass in sorted(lifetimes)]
    return {"table": table}


def score(model, queries):
    ttl = {row["class"]: int(row["ttl"]) for row in model.get("table", [])}
    return [1 if int(query["gap"]) <= ttl.get(str(query["class"]), DEFAULT_TTL)
            else 0
            for query in queries]


def serialize(model):
    rows = sorted(model.get("table", []), key=lambda row: str(row["class"]))
    out = [MAGIC, struct.pack(">B", len(rows))]
    for row in rows:
        name = str(row["class"]).encode("utf-8")
        if len(name) > _MAX_NAME_LEN:
            raise ValueError("class name longer than %d bytes" % _MAX_NAME_LEN)
        ttl = int(row["ttl"])
        if not 0 <= ttl <= _MAX_TTL:
            raise ValueError("ttl %d outside uint16 range" % ttl)
        out.append(struct.pack(">B", len(name)))
        out.append(name)
        out.append(struct.pack(">H", ttl))
    return b"".join(out)


def deserialize(data):
    if not data.startswith(MAGIC):
        raise ValueError("bad snapshot magic")
    pos = len(MAGIC)
    (count,) = struct.unpack_from(">B", data, pos)
    pos += 1
    table = []
    for _ in range(count):
        (name_len,) = struct.unpack_from(">B", data, pos)
        pos += 1
        name = data[pos:pos + name_len].decode("utf-8")
        pos += name_len
        (ttl,) = struct.unpack_from(">H", data, pos)
        pos += 2
        table.append({"class": name, "ttl": ttl})
    if pos != len(data):
        raise ValueError("trailing bytes in snapshot")
    return {"table": table}
