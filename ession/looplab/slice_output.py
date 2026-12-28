"""Write the slicer's loops to files, with a summary and a listening page."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

from ession.audio import Audio
from ession.looplab.autokit_cli import MP3_SAMPLE_RATES
from ession.looplab.analysis import resample
from ession.looplab.cutting import PieceSet
from ession.looplab.output import MP3_NOTE
from ession.looplab.render import exact_tempo
from ession.looplab.slicer import (
    SliceSettings,
    SliceVariation,
    key_remark,
    project_tempo,
    variation_settings,
)


def credit_of(audio: Audio) -> dict[str, str]:
    """The ``artist`` and ``comment`` tags of a recording, where present."""
    return {k: audio.metadata[k] for k in ("artist", "comment") if audio.metadata.get(k)}


def write_slices(
    variations: list[SliceVariation], out_dir: str | Path, pieces: PieceSet,
    settings: SliceSettings, fmt: str = "wav", preset: str = "",
) -> dict:
    """Write every loop, ``loops.json`` and ``index.html``. Returns the summary.

    WAV and FLAC files have 24 bits. Every file gets the credit tags of
    the recording. If a loop has several voices, each voice is also
    written to a file of its own; together they add up to the mix.
    """
    fmt = fmt.lower()
    if fmt not in Audio.FORMATS:
        raise ValueError(f"Unknown format {fmt!r}; use one of {Audio.FORMATS}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    material = pieces.material
    credit = credit_of(material.audio)
    entries = []
    seen: dict[bytes, int] = {}
    for var in variations:
        warnings = []
        if not var.events:
            warnings.append("This loop is silent: every event was left out.")
        elif not var.mix.any():
            warnings.append("This loop is silent: nothing audible is left of its pieces.")
        same = seen.setdefault(hashlib.sha256(var.mix.tobytes()).digest(), var.index)
        if var.mix.any() and same != var.index:
            warnings.append(
                f"This loop is the same as variation {same}. Raise the change, use more pieces, "
                "or choose another order to get different loops."
            )
        own = variation_settings(settings, var.index - 1)
        stem = f"{own.order.method}_{var.tempo:g}bpm_seed{settings.seed}_v{var.index}"
        files = {}
        names = ["mix", *(f"voice {i + 1}" for i in range(len(var.voices)))]
        for i, layer in enumerate(names):
            name = f"{stem}{'' if i == 0 else f'_voice{i}'}.{fmt}"
            audio = var.audio(None if i == 0 else i - 1)
            if fmt == "mp3" and audio.sample_rate not in MP3_SAMPLE_RATES:
                audio = resample(audio, 48000 if audio.sample_rate > 48000 else 44100)
            audio.metadata = {**credit, "title": Path(name).stem}
            audio.write(out / name, format=fmt)
            files[layer] = name
        entries.append({
            "style": own.order.method,
            "variation": var.index,
            "tempo": var.tempo,
            "tempo_exact": exact_tempo(var.tempo, var.sample_rate),
            "bars": var.bars,
            "samples": len(var.mix),
            "seconds": round(len(var.mix) / var.sample_rate, 4),
            "description": var.description,
            "change": own.order.change,
            "order": [
                [round(e.start / var.sample_rate, 4), e.piece + 1] for e in var.events
            ],
            "warnings": warnings,
            "files": files,
        })
    remarks = [*material.notes, *pieces.notes]
    if remark := key_remark(pieces, settings.treat):
        remarks.append(remark)
    summary = {
        "kind": "slices",
        "source": material.name,
        "source_credit": credit,
        "source_timing": material.timing,
        "source_tempo": material.tempo,
        "source_tempo_origin": material.tempo_origin,
        "source_tempo_estimate": material.judgement.text() if material.judgement else None,
        "project_tempo_origin": project_tempo(settings.tempo, [material])[1],
        "preset": preset,
        "settings": {
            **settings.values(), "format": fmt,
            "excluded_pieces": [i + 1 for i in settings.excluded],
        },
        "cut": pieces.summary(),
        "notes": [*remarks, *([MP3_NOTE] if fmt == "mp3" else [])],
        "variations": entries,
    }
    (out / "loops.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "index.html").write_text(render_slices_page(summary), encoding="utf-8")
    return summary


PAGE_STYLE = """
body { font: 15px/1.5 system-ui, sans-serif; margin: 2rem auto; padding: 0 1rem;
  max-width: 62rem; color: #1d1d1f; background: #fafaf7; }
h1 { font-size: 1.4rem; } h2 { font-size: 1.1rem; margin-top: 2rem; }
.loop { border-top: 1px solid #ddd; padding: .8rem 0; }
.loop h3 { margin: 0; font-size: 1rem; } .loop p { margin: .2rem 0; }
.players { display: flex; flex-wrap: wrap; gap: .6rem; }
.players div { font-size: .8rem; color: #555; } audio { display: block; width: 230px; }
.note { background: #fff6d6; padding: .4rem .6rem; } small { color: #555; }
"""


def loops_html(summary: dict, folder: str = "") -> str:
    """The players and descriptions of all variations."""
    e = html.escape
    rows = []
    for v in summary["variations"]:
        players = "".join(
            f"<div>{e(layer[0].upper() + layer[1:])}<audio controls loop preload=none "
            f"src=\"{e(folder + name)}\"></audio></div>"
            for layer, name in v["files"].items()
        )
        warnings = "".join(f"<p class=note>{e(w)}</p>" for w in v["warnings"])
        rows.append(
            f"<div class=loop><h3>{e(v['style'].capitalize())} {v['variation']}</h3>"
            f"<p>{v['bars']} bars, exact tempo {v['tempo_exact']:.4f} BPM</p>"
            f"<div class=players>{players}</div><p><small>{e(v['description'])}</small></p>"
            f"{warnings}</div>"
        )
    return "".join(rows)


def render_slices_page(summary: dict) -> str:
    """A plain HTML page to play the loops."""
    e = html.escape
    notes = "".join(f"<p class=note>{e(n)}</p>" for n in summary["notes"])
    credit = summary["source_credit"]
    text = credit.get("comment") or credit.get("artist")
    credit_html = f"<p>Source credit: {e(text)}</p>" if text else ""
    tempo = summary["source_tempo"]
    tempo_text = f"{tempo:.2f} BPM ({summary['source_tempo_origin']})" if tempo else summary["source_tempo_origin"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>Loops from {e(summary['source'])}</title><style>{PAGE_STYLE}</style></head><body>
<h1>Loops from {e(summary['source'])}</h1>
<p>Source tempo: {e(tempo_text)}. Project tempo:
{summary['variations'][0]['tempo']:.2f} BPM ({e(summary['project_tempo_origin'])}). The recording was cut into
{len(summary['cut']['pieces'])} pieces. Seed {summary['settings']['seed']}. Every setting is
in <a href="loops.json">loops.json</a>.</p>
<p>Every player repeats its loop. A browser can leave a tiny gap where a loop starts again, so
judge the join in Audacity. Type the exact tempo into your music program to match its grid.</p>
{credit_html}{notes}{loops_html(summary)}
</body></html>
"""
