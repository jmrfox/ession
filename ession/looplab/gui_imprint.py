"""The controls of the imprint on the loop lab's page.

The imprint is explained in :mod:`ession.looplab.imprinting`. Only the
controls that the chosen method uses are visible.
"""

from __future__ import annotations

import gradio as gr

from ession.looplab.imprinting import METHOD_HELP, METHODS, SOUNDS, USES, ImprintSettings

IMPRINT_SWEEPS = {
    "imprint.method": ("Imprint: method", None, None),
    "imprint.amount": ("Imprint: amount", 0, 1),
    "imprint.evened": ("Imprint: even out", 0, 1),
    "imprint.fill": ("Imprint: add what is missing", 0, 1),
    "imprint.position": ("Imprint: start of the passage", 0, 1),
    "imprint.shift": ("Imprint: move the bands up", 0, 12),
    "imprint.bands": ("Imprint: number of bands", 8, 64),
    "imprint.smoothing": ("Imprint: smoothing", 2, 100),
    "imprint.decay": ("Imprint: fading time", 0.2, 3),
    "imprint.detail": ("Imprint: detail of the tone colour", 10, 150),
    "imprint.balance": ("Imprint: weight of the leader", 0.2, 0.8),
    "imprint.together": ("Imprint: moments at once", 1, 20),
    "imprint.direction": ("Imprint: direction", None, None),
}

SPECIAL = (*dict.fromkeys(name for used in USES.values() for name in used), "find", "position", "length")
"""Controls that are hidden while they have no effect."""


def imprint_controls(start: dict, directions: dict[str, str]) -> dict[str, gr.components.Component]:
    """Draw the controls. Returns them by the names of the settings."""
    made: dict[str, gr.components.Component] = {}
    method = start["imprint.method"]
    settings = ImprintSettings(**{key: start[f"imprint.{key}"] for key in ("method", "sound", "find")})

    def slider(name, label, low, high, step, info=None):
        name = f"imprint.{name}"
        short = name.partition(".")[2]
        made[name] = gr.Slider(
            low, high, start[name], step=step, label=label, info=info,
            visible=settings.has_effect(short),
        )

    with gr.Column(min_width=300), gr.Group():
        gr.Markdown(
            "### Imprint\nThe follower is heard, and the rhythm and tone colour of the leader "
            "shape its sound. The result is the follower's new track.", container=True,
        )
        made["imprint.on"] = gr.Checkbox(start["imprint.on"], label="Use the imprint")
        made["imprint.direction"] = gr.Dropdown(
            [(text, key) for key, text in directions.items()], value=start["imprint.direction"],
            label="Direction",
        )
        made["imprint.method"] = gr.Dropdown(
            [(text, key) for key, text in METHODS.items()], value=method, label="Method",
            info="How the leader shapes the follower.",
        )
        help_text = gr.Markdown(METHOD_HELP[method], container=True)
        slider("amount", "Amount", 0, 1, 0.05,
               "0 leaves the follower's track as it was, 1 gives only the imprint.")
        made["imprint.keep"] = gr.Checkbox(
            start["imprint.keep"], label="Also keep the leader's own track",
            info="Otherwise it is muted, so that only the imprint is heard.",
        )
        with gr.Accordion("More", open=False):
            slider("evened", "Even out", 0, 1, 0.05,
                   "Removes the balance of low and high that a sound has of its own, which makes "
                   "the imprint clearer. It acts on the follower, and on the leader if the method "
                   "rebuilds it.")
            slider("bands", "Number of bands", 4, 100, 1, "More bands follow the leader more exactly.")
            slider("shift", "Move the bands up", -24, 24, 1,
                   "At 6, each band of the leader controls the band six places higher.")
            slider("smoothing", "Smoothing (milliseconds)", 0, 500, 1,
                   "Higher values make the bands follow more slowly.")
            slider("decay", "Fading time (seconds)", 0.05, 6, 0.05,
                   "How long each hit rings in the follower.")
            slider("detail", "Detail of the tone colour", 4, 200, 1,
                   "Higher values follow the leader's spectrum more closely.")
            slider("balance", "Weight of the leader", 0, 1, 0.05,
                   "0 keeps the follower's spectrum, 1 takes the leader's.")
            slider("together", "Moments at once", 1, 30, 1,
                   "Fewer moments keep the follower easier to recognize, more come closer to the leader.")
            slider("fill", "Add what is missing", 0, 1, 0.05,
                   "Adds from the leader only what the follower's sound lacks, such as bass or "
                   "sharp attacks. 0 is a pure imprint, which can be layered with other tracks.")
            made["imprint.sound"] = gr.Dropdown(
                [(text, key) for key, text in SOUNDS.items()], value=start["imprint.sound"],
                label="Sound of the follower",
                info="A passage sounds without the cuts of the pieces, and the order of the "
                "pieces does not matter then.",
            )
            made["imprint.find"] = gr.Checkbox(
                start["imprint.find"], label="Find a loud passage with few pauses",
                info="Otherwise you choose where the passage starts.",
                visible=settings.has_effect("find"),
            )
            slider("position", "Start of the passage", 0, 1, 0.01,
                   "0 is the start of the recording and 1 its end.")
            made["imprint.length"] = gr.Number(
                start["imprint.length"], minimum=0, maximum=600,
                label="Length of the passage (seconds)", info="0 is as long as the loop, or up to 60 seconds "
                "if the leader is rebuilt from moments.", visible=settings.has_effect("length"),
            )

    def show(method, sound, find):
        now = ImprintSettings(method=method, sound=sound, find=find)
        return [METHOD_HELP[method], *(gr.update(visible=now.has_effect(name)) for name in SPECIAL)]

    # "change" also reacts when a starting point sets the values.
    deciding = [made[f"imprint.{name}"] for name in ("method", "sound", "find")]
    gr.on(
        [c.change for c in deciding], show, deciding,
        [help_text, *(made[f"imprint.{name}"] for name in SPECIAL)], show_progress="hidden",
    )
    return made


__all__ = ["IMPRINT_SWEEPS", "imprint_controls"]
