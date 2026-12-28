"""Reads an Audacity project file back, for the tests.

It follows Audacity's own reading code and shares nothing with
``ession.audacity``, so a mistake there is not repeated here. It also reads
the ``.aup4`` files that Audacity 4 saves.
"""

import sqlite3
import struct
from contextlib import closing
from pathlib import Path

import numpy as np

NUMBERS = {4: "<i", 5: "<?", 6: "<i", 7: "<q", 8: "<I"}
SAMPLES = {0x00020001: ("<i2", 2**15), 0x00040001: ("<i4", 2**23), 0x0004000F: ("<f4", 1)}


def parse(data: bytes) -> dict:
    """The description as nested dictionaries with ``tag``, ``values`` and ``children``."""
    at, names, size = 0, {}, 0
    root = {"tag": "", "values": {}, "children": []}
    stack = [root]

    def take(form):
        nonlocal at
        value = struct.unpack_from(form, data, at)[0]
        at += struct.calcsize(form)
        return value

    def text(length):
        nonlocal at
        raw = data[at:at + length]
        assert len(raw) == length
        at += length
        return raw.decode({1: "utf-8", 2: "utf-16-le", 4: "utf-32-le"}[size])

    while at < len(data):
        kind = take("<B")
        if kind == 0:
            size = take("<B")
        elif kind == 15:
            number = take("<H")
            names[number] = text(take("<H"))
        elif kind in (11, 12):
            text(take("<i"))
        elif kind == 1:
            node = {"tag": names[take("<H")], "values": {}, "children": []}
            stack[-1]["children"].append(node)
            stack.append(node)
        elif kind == 2:
            assert stack.pop()["tag"] == names[take("<H")]
        else:
            name = names[take("<H")]
            if kind == 3:
                value = text(take("<i"))
            elif kind in (9, 10):
                value = take("<f" if kind == 9 else "<d")
                take("<i")
            elif kind == 16:
                length = take("<i")
                at += length
                continue
            else:
                value = take(NUMBERS[kind])
            stack[-1]["values"][name] = value
    assert stack == [root]
    return root["children"][0]


def children(node, tag):
    return [c for c in node["children"] if c["tag"] == tag]


def read_project(path) -> dict:
    """Tempo, rate, tags and tracks. Each track has ``data`` with one column per channel."""
    with closing(sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        header = [db.execute(f"PRAGMA {p}").fetchone()[0] for p in ("application_id", "user_version")]
        dictionary, body = db.execute("SELECT dict, doc FROM project WHERE id = 1").fetchone()
        project = parse(dictionary + body)
        tracks = []
        joins = False
        for node in children(project, "wavetrack"):
            clips = []
            for clip in children(node, "waveclip"):
                (sequence,) = children(clip, "sequence")
                parts, at = [np.zeros(0)], 0
                for block in children(sequence, "waveblock"):
                    assert block["values"]["start"] == at
                    form, raw = db.execute(
                        "SELECT sampleformat, samples FROM sampleblocks WHERE blockid = ?",
                        (block["values"]["blockid"],),
                    ).fetchone()
                    kind, scale = SAMPLES[form]
                    parts.append(np.frombuffer(raw, kind) / scale)
                    at += len(parts[-1])
                assert sequence["values"]["numsamples"] == at
                clips.append({**clip["values"], "data": np.concatenate(parts)})
            if joins:
                for left, right in zip(tracks[-1]["clips"], clips, strict=True):
                    left["data"] = np.column_stack([left["data"], right["data"]])
            else:
                for clip in clips:
                    clip["data"] = clip["data"][:, np.newaxis]
                tracks.append({**node["values"], "clips": clips})
            joins = node["values"]["linked"] != 0
    tags = {
        t["values"]["name"]: t["values"]["value"]
        for group in children(project, "tags") for t in children(group, "tag")
    }
    return {
        "header": header, "values": project["values"], "tags": tags, "tracks": tracks,
        "tempo": project["values"]["time_signature_tempo"], "rate": project["values"]["rate"],
    }
