"""Write tracks and mixes to files, with a summary and a listening page.

The layout is ready for a music program. Every file of a variation has the
same number of samples and starts at time zero, no volume has to be
changed, and ``loops.json`` lists the tracks in order.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path

from ession.audio import Audio
from ession.looplab.autokit_cli import MP3_SAMPLE_RATES
from ession.looplab.cutting import PieceSet
from ession.looplab.interaction import (
    LABELS,
    Interaction,
    InteractionSettings,
    remarks,
    result_tempo,
)
from ession.looplab.output import MP3_NOTE
from ession.looplab.render import exact_tempo
from ession.looplab.slice_output import PAGE_STYLE, credit_of, loops_html


def short_name(name: str) -> str:
    """A file name as a short part of other file names."""
    return re.sub(r"[^A-Za-z0-9]+", "-", Path(name).stem).strip("-")[:32].strip("-") or "recording"


def all_credits(sets: list[PieceSet]) -> dict[str, str]:
    """The ``artist`` and ``comment`` tags for files made from all recordings.

    A recording without a credit is named by its file, so that no source is
    left out silently.
    """
    artists, comments = [], []
    for label, p in zip(LABELS, sets):
        credit = credit_of(p.material.audio)
        artist = credit.get("artist")
        if artist and artist not in artists:
            artists.append(artist)
        text = credit.get("comment") or f"{p.material.name} by {artist or 'an unknown artist'}"
        comments.append(f"{label}: {text}")
    return {k: v for k, v in (("artist", "; ".join(artists)), ("comment", " | ".join(comments))) if v}


def mp3_rate(rate: int) -> int:
    """The nearest sample rate that an MP3 file can have."""
    return rate if rate in MP3_SAMPLE_RATES else 48000 if rate > 48000 else 44100


def write_interactions(
    made: list[Interaction], out_dir: str | Path, sets: list[PieceSet],
    settings: InteractionSettings, fmt: str = "wav", preset: str = "",
) -> dict:
    """Write every track and mix, ``loops.json`` and ``index.html``.

    WAV and FLAC files have 24 bits. Every file names all recordings in its
    tags. Returns the summary that is also written to ``loops.json``.
    """
    fmt = fmt.lower()
    if fmt not in Audio.FORMATS:
        raise ValueError(f"Unknown format {fmt!r}; use one of {Audio.FORMATS}")
    if fmt == "mp3" and any(m.sample_rate not in MP3_SAMPLE_RATES for m in made):
        raise ValueError(f"MP3 files can only have these sample rates: {MP3_SAMPLE_RATES}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    credit = all_credits(sets)
    names = [short_name(p.material.name) for p in sets]
    entries = []
    seen: dict[bytes, int] = {}
    for var in made:
        warnings = list(var.warnings)
        content = hashlib.sha256(b"".join(t.tobytes() for t in var.tracks)).digest()
        same = seen.setdefault(content, var.index)
        if same != var.index:
            warnings.append(
                f"This variation is the same as variation {same}. Raise the change of a recording, "
                "lower the similarity, or compare the interactions or one control instead."
            )
        files, stem = {}, f"v{var.index:02d}"
        for i in (None, *range(len(var.tracks))):
            layer = "mix" if i is None else f"track {LABELS[i]}"
            name = f"{stem}_mix.{fmt}" if i is None else f"{stem}_{LABELS[i]}_{names[i]}.{fmt}"
            audio = var.audio(i)
            audio.metadata = {**credit, "title": Path(name).stem}
            audio.write(out / name, format=fmt)
            files[layer] = name
        entries.append({
            "style": var.style,
            "variation": var.index,
            "tempo": var.tempo,
            "tempo_exact": exact_tempo(var.tempo, var.sample_rate),
            "bars": var.bars,
            "sample_rate": var.sample_rate,
            "samples": len(var.tracks[0]),
            "seconds": round(len(var.tracks[0]) / var.sample_rate, 4),
            "description": var.description,
            "settings": var.settings.values(),
            # Start in seconds, recording, piece (from 1) and volume.
            "events": {
                LABELS[i]: [
                    [round(e.start / var.sample_rate, 4), LABELS[e.source], e.piece + 1, round(e.gain, 4)]
                    for e in events
                ]
                for i, events in enumerate(var.events)
            },
            # Share of each track's loudness that is left in the mix that is played.
            "audibility": {LABELS[i]: round(v, 3) for i, v in enumerate(var.audible)},
            "warnings": warnings,
            "files": files,
        })
    summary = {
        "kind": "interaction",
        "source": " + ".join(p.material.name for p in sets),
        "folder_name": "_".join(names),
        "source_credit": credit,
        "recordings": [
            {
                "label": label,
                "name": p.material.name,
                "credit": credit_of(p.material.audio),
                "timing": p.material.timing,
                "tempo": p.material.tempo,
                "tempo_origin": p.material.tempo_origin,
                "tempo_estimate": p.material.judgement.text() if p.material.judgement else None,
                "excluded_pieces": [i + 1 for i in own.excluded],
                "cut": p.summary(),
            }
            for label, p, own in zip(LABELS, sets, settings.recordings)
        ],
        "project_tempo": dict(zip(("bpm", "origin"), result_tempo(sets, settings))),
        "preset": preset,
        "settings": {**settings.values(), "format": fmt},
        "notes": [*remarks(sets, settings), *([MP3_NOTE] if fmt == "mp3" else [])],
        "variations": entries,
    }
    (out / "loops.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "index.html").write_text(render_interactions_page(summary), encoding="utf-8")
    return summary


def render_interactions_page(summary: dict) -> str:
    """A plain HTML page to play the mixes and tracks."""
    e = html.escape
    rows = []
    for r in summary["recordings"]:
        tempo = f"{r['tempo']:.2f} BPM ({r['tempo_origin']})" if r["tempo"] else r["tempo_origin"]
        credit = r["credit"].get("comment") or r["credit"].get("artist") or "no credit in the file"
        rows.append(
            f"<li><strong>{r['label']}</strong>: {e(r['name'])}, {e(tempo)}, "
            f"{len(r['cut']['pieces'])} pieces.<br><small>Credit: {e(credit)}</small></li>"
        )
    notes = "".join(f"<p class=note>{e(n)}</p>" for n in summary["notes"])
    room = summary["settings"].get("room")
    total = (
        f"The mix is only for listening: Make room is at {room:g}, which changes the mix and not "
        "the tracks. The tracks therefore do not add up to it exactly." if room
        else "The mix is the sum of the tracks."
    )
    title = "Two recordings" if len(rows) == 2 else f"{len(rows)} recordings"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>{title}: {e(summary['source'])}</title><style>{PAGE_STYLE}</style></head><body>
<h1>{title} that act on each other</h1>
<ul>{''.join(rows)}</ul>
<p>Every variation has one new track for each recording, and a mix. {total} In
Audacity, import the tracks at time zero and leave their volume as it is. Type the exact tempo
into your music program to match its grid. Seed {summary['settings']['seed']}. Every setting is in
<a href="loops.json">loops.json</a>.</p>
<p>Every player repeats its loop. A browser can leave a tiny gap where a loop starts again, so
judge the join in Audacity.</p>
{notes}{loops_html(summary)}
</body></html>
"""
