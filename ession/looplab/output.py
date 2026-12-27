"""Write loop variations to files, with a summary and a listening page."""

from __future__ import annotations

import html
import json
from pathlib import Path

from ession.audio import Audio
from ession.looplab.analysis import SourceAnalysis
from ession.looplab.render import LAYERS, LoopSettings, LoopVariation, exact_tempo

MP3_NOTE = (
    "MP3 files carry a short silence at the start and end, so they do not "
    "loop cleanly. Use WAV or FLAC for loops you want to repeat."
)


def file_name(var: LoopVariation, layer: str, fmt: str) -> str:
    """For example ``techno_145bpm_v2_low.wav``. The tempo is in the name."""
    return f"{var.style}_{var.tempo:g}bpm_v{var.index}_{layer}.{fmt}"


def source_credit(analysis: SourceAnalysis) -> dict[str, str]:
    """The source file's ``artist`` and ``comment`` tags, where present.

    Freesound downloads, for example, carry a credit line in ``comment``.
    """
    tags = analysis.audio.metadata
    return {k: tags[k] for k in ("artist", "comment") if tags.get(k)}


def write_loops(
    variations: list[LoopVariation],
    out_dir: str | Path,
    analysis: SourceAnalysis,
    settings: LoopSettings,
    fmt: str = "wav",
    source_name: str = "",
) -> dict:
    """Write every variation's mix and layers, ``loops.json`` and ``index.html``.

    WAV and FLAC files are 24-bit. Every file gets the source's credit
    tags (``artist`` and ``comment``, see :func:`source_credit`) and its
    own name as ``title``. Returns the summary that is also written to
    ``loops.json``.
    """
    fmt = fmt.lower()
    if fmt not in Audio.FORMATS:
        raise ValueError(f"Unknown format {fmt!r}; use one of {Audio.FORMATS}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    credit = source_credit(analysis)
    entries = []
    for var in variations:
        files = {}
        for layer in ("mix", *LAYERS):
            name = file_name(var, layer, fmt)
            audio = var.audio(layer)
            audio.metadata = {**credit, "title": Path(name).stem}
            audio.write(out / name, format=fmt)
            files[layer] = name
        entries.append(
            {
                "style": var.style,
                "variation": var.index,
                "tempo": var.tempo,
                "tempo_exact": exact_tempo(var.tempo, var.sample_rate),
                "bars": var.bars,
                "samples": len(var.mix),
                "seconds": round(len(var.mix) / var.sample_rate, 4),
                "description": var.description,
                "sounds": var.origin,
                "spectral_flatness": round(var.flatness, 3),
                "warnings": var.warnings,
                "files": files,
            }
        )
    summary = {
        "source": source_name,
        "source_credit": credit,
        "analysis": analysis.summary(),
        "settings": {
            "styles": list(settings.styles),
            "variations": settings.variations,
            "bars": settings.resolved_bars(),
            "tempo": settings.tempo,
            "density": settings.density,
            "destruction": settings.destruction,
            "drift": settings.drift,
            "seed": settings.seed,
            "format": fmt,
        },
        "notes": [MP3_NOTE] if fmt == "mp3" else [],
        "variations": entries,
    }
    (out / "loops.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "index.html").write_text(render_page(summary), encoding="utf-8")
    return summary


def render_page(summary: dict) -> str:
    """A plain HTML page with play buttons for every file."""
    e = html.escape
    s = summary["settings"]
    a = summary["analysis"]
    tempo_text = (
        f"{a['tempo_estimate']} BPM (estimate)" if a["tempo_estimate"] else "none found"
    )
    hits = a["hits"]
    notes = "".join(f"<p class=note>{e(n)}</p>" for n in summary["notes"] + a["notes"])
    credit = summary.get("source_credit") or {}
    credit_text = credit.get("comment") or credit.get("artist")
    credit_html = f"<p>Source credit: {e(credit_text)}</p>" if credit_text else ""
    rows = []
    for v in summary["variations"]:
        cells = "".join(
            f"<td><div class=lbl>{e(layer)}</div>"
            f"<audio controls loop preload=none src=\"{e(v['files'][layer])}\"></audio></td>"
            for layer in ("mix", *LAYERS)
        )
        warn = "".join(f"<div class=warn>{e(w)}</div>" for w in v["warnings"])
        sounds = "; ".join(f"{k}: {val}" for k, val in sorted(v["sounds"].items()))
        rows.append(
            f"<tr><th>{e(v['style'])} {v['variation']}<br><small>{v['tempo']:g} BPM, "
            f"{v['bars']} bars<br>exact: {v['tempo_exact']:.4f} BPM</small></th>{cells}</tr>"
            f"<tr class=desc><td></td><td colspan=4>{e(v['description'])}"
            f"<br><small>Sounds: {e(sounds)}</small>{warn}</td></tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Loops from {e(summary['source'])}</title>
<style>
body {{ font: 15px/1.45 system-ui, sans-serif; margin: 2rem; color: #1d1d1f; background: #fafaf7; }}
h1 {{ font-size: 1.3rem; margin-bottom: .2rem; }}
table {{ border-collapse: collapse; margin-top: 1rem; }}
th {{ text-align: left; padding: .5rem 1rem .5rem 0; vertical-align: top; white-space: nowrap; }}
td {{ padding: .3rem .4rem; vertical-align: top; }}
tr.desc td {{ font-size: .85rem; color: #555; padding-bottom: 1.2rem; border-bottom: 1px solid #ddd; }}
audio {{ width: 210px; }}
.lbl {{ font-size: .75rem; text-transform: uppercase; letter-spacing: .05em; color: #777; }}
.note {{ background: #fff6d6; padding: .4rem .6rem; }}
.warn {{ color: #a33; margin-top: .3rem; }}
</style></head><body>
<h1>Loops from {e(summary['source'])}</h1>
<p>Source tempo: {e(tempo_text)}. Hits found: {hits['low']} low, {hits['mid']} middle,
{hits['high']} high. Settings: density {s['density']}, destruction {s['destruction']},
drift {s['drift']}, seed {s['seed']}, {s['bars']} bars, format {e(s['format'])}.</p>
<p>Each row is one variation. The three layers line up exactly: in Audacity, import
them and leave them at time zero. Played together at full volume they make the mix.
The exact tempo under each name is the one to type into Audacity or another
music program so that its grid matches the loop; it differs from the tempo in
the file name by less than 0.05%. Every player repeats its file. Browsers can leave a tiny gap where a file starts
again, so judge the join in Audacity, which loops without a gap.</p>
{credit_html}
{notes}
<table>{''.join(rows)}</table>
</body></html>
"""
