"""The tab of the loop lab's page in which two recordings act on each other.

The interactions are explained in :mod:`ession.looplab.interaction`.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import gradio as gr

from ession.audio import Audio
from ession.looplab import session
from ession.looplab.gui_imprint import IMPRINT_SWEEPS, imprint_controls
from ession.looplab.gui_parts import (
    SOURCE_QUEUE,
    check_open,
    connect_source,
    explained,
    fill_recipe,
    piece_viewer,
    recipe_controls,
    results_area,
    source_inputs,
    source_steps,
)
from ession.looplab.interaction import (
    CHOOSES,
    COMPARE,
    DIRECTIONS,
    LABELS,
    LEVELS,
    MODES,
    PICKS,
    PRESETS_BETWEEN,
    InteractionSettings,
    RecordingSettings,
    apply_preset,
    apply_recipe,
)
from ession.looplab.slicer import PRESETS

COUNT = 2
"""Recordings on the page. The code below works for more."""

PLAIN = "Leave it as it is (cut at its hits)"

SWEEPS = {
    "rhythm.share": ("Rhythm: share of the events", 0, 1),
    "rhythm.follow": ("Rhythm: follow the loudness", 0, 1),
    "rhythm.own": ("Rhythm: own events that stay", 0, 1),
    "rhythm.direction": ("Rhythm: direction", None, None),
    "rhythm.choose": ("Rhythm: which piece plays", None, None),
    "match.share": ("Matching: share replaced", 0, 1),
    "match.similarity": ("Matching: similarity", 0, 1),
    "match.tone": ("Matching: weight of tone colour", 0, 1),
    "match.loudness": ("Matching: weight of loudness", 0, 1),
    "match.length": ("Matching: weight of length", 0, 1),
    "match.pitch": ("Matching: weight of pitch", 0, 1),
    "match.relative": ("Matching: compare within each recording", 0, 1),
    "match.limit": ("Matching: repeat limit", 1, 8),
    "match.follow": ("Matching: keep the replaced loudness", 0, 1),
    "match.direction": ("Matching: direction", None, None),
    "control.depth": ("Loudness control: depth", 0, 48),
    "control.range": ("Loudness control: range", 6, 48),
    "control.attack": ("Loudness control: attack", 1, 200),
    "control.release": ("Loudness control: release", 20, 1000),
    "control.mode": ("Loudness control: lower or raise", None, None),
    "control.direction": ("Loudness control: direction", None, None),
    **IMPRINT_SWEEPS,
    "a.treat.harshness": ("A: harshness", -1, 1),
    "b.treat.harshness": ("B: harshness", -1, 1),
    "a.treat.choke": ("A: stop a piece when the next one starts", 0, 1),
    "b.treat.choke": ("B: stop a piece when the next one starts", 0, 1),
    "a.order.thin": ("A: leave out weak hits", 0, 0.8),
    "b.order.thin": ("B: leave out weak hits", 0, 0.8),
    "a.order.change": ("A: change of the order", 0, 1),
    "b.order.change": ("B: change of the order", 0, 1),
    "a.order.method": ("A: way to order", None, None),
    "b.order.method": ("B: way to order", None, None),
    "b.treat.transpose": ("B: move all pieces (semitones)", -12, 12),
}
"""Controls that can change in steps, with useful first and last values.
Controls without values step through their options."""


def _interaction_controls(start: dict) -> dict[str, gr.components.Component]:
    """Draw the interactions side by side."""
    made: dict[str, gr.components.Component] = {}

    def slider(name, label, low, high, step, info=None):
        made[name] = gr.Slider(low, high, start[name], step=step, label=label, info=info)

    def choice(name, label, options, info=None):
        pairs = [(text, key) for key, text in options.items()]
        made[name] = gr.Dropdown(pairs, value=start[name], label=label, info=info)

    def switch(name, label):
        made[name] = gr.Checkbox(start[name], label=label)

    with gr.Row():
        with gr.Column(min_width=300), gr.Group():
            gr.Markdown("### Rhythm\nThe follower plays its pieces when the leader plays.",
                        container=True)
            switch("rhythm.on", "Use the rhythm")
            choice("rhythm.direction", "Direction", DIRECTIONS)
            slider("rhythm.share", "Share of the leader's events", 0, 1, 0.05,
                   "1 plays at every event of the leader, 0 at none.")
            slider("rhythm.follow", "Follow the leader's loudness", 0, 1, 0.05,
                   "0 keeps the loudness of the follower's pieces, 1 copies that of the leader.")
            with gr.Accordion("More", open=False):
                choice("rhythm.pick", "Which events are taken first", PICKS)
                choice("rhythm.choose", "Which piece the follower plays", CHOOSES)
                slider("rhythm.own", "The follower's own events that stay", 0, 1, 0.05,
                       "0 replaces its own rhythm, 1 adds the new events to it.")
        with gr.Column(min_width=300), gr.Group():
            gr.Markdown(
                "### Matching\nPieces of the leader are replaced by the most similar pieces of the "
                "follower. They play in the leader's track.", container=True,
            )
            switch("match.on", "Use matching")
            choice("match.direction", "Direction", DIRECTIONS)
            slider("match.share", "Share replaced", 0, 1, 0.05,
                   "The chance that a piece of the leader is replaced.")
            slider("match.similarity", "Similarity", 0, 1, 0.05,
                   "1 always takes the most similar piece, 0 takes any piece.")
            slider("match.limit", "Repeat limit", 0, 32, 1,
                   "How often one piece may be used before all others had their turn. 0 is no limit.")
            with gr.Accordion("What counts as similar", open=True):
                slider("match.tone", "Tone colour", 0, 1, 0.05)
                slider("match.loudness", "Loudness", 0, 1, 0.05)
                slider("match.length", "Length", 0, 1, 0.05)
                slider("match.pitch", "Pitch", 0, 1, 0.05,
                       "Only for pieces with a clear pitch. Noise, drums and chords have none.")
            with gr.Accordion("More", open=False):
                slider("match.relative", "Compare within each recording", 0, 1, 0.05,
                       "0 compares the sounds as they are. 1 matches, for example, the brightest "
                       "piece of a dark recording with the brightest piece of a bright one.")
                slider("match.follow", "Keep the loudness of the replaced piece", 0, 1, 0.05)
                switch("match.same", "A piece that returns is replaced in the same way again")
        with gr.Column(min_width=300), gr.Group():
            gr.Markdown("### Loudness control\nThe loudness of the leader's track changes the "
                        "volume of the follower's track.", container=True)
            switch("control.on", "Use loudness control")
            choice("control.direction", "Direction", DIRECTIONS)
            choice("control.mode", "Effect", MODES)
            slider("control.depth", "Depth (decibels)", 0, 60, 1,
                   "The largest change. 6 decibels halve the height of the waveform, 48 is almost silent.")
            slider("control.attack", "Attack (milliseconds)", 0, 500, 1,
                   "How fast the control sets in when the leader becomes loud.")
            slider("control.release", "Release (milliseconds)", 0, 2000, 10,
                   "How fast it ends when the leader becomes quiet.")
            with gr.Row():
                for name, label, info in (
                    ("control.low", "Listen from (hertz)", "Only this band of the leader counts."),
                    ("control.high", "Listen to (hertz)", "20 to 150 is the bass and kick range."),
                ):
                    made[name] = gr.Number(start[name], minimum=0, maximum=24000, label=label,
                                           info=info, min_width=120)
            with gr.Accordion("More", open=False):
                slider("control.range", "Range (decibels)", 1, 60, 1,
                       "The control starts when the leader is this far below its loudest moment. "
                       "A larger range also reacts to quiet sounds.")
        made |= imprint_controls(start, DIRECTIONS)
    return made


def _project_controls(start: dict) -> dict[str, gr.components.Component]:
    """Draw the controls for all results, and for what is compared."""
    made: dict[str, gr.components.Component] = {}
    with gr.Row():
        with gr.Column(min_width=300), gr.Group():
            gr.Markdown("### Compare", container=True)
            made["compare"] = gr.Dropdown(
                [(text, key) for key, text in COMPARE.items()], value="interactions",
                label="What differs between the variations",
                info="Three interactions that are switched on give eight combinations, and four give sixteen.",
            )
            made["variations"] = gr.Slider(
                1, 24, start["variations"], step=1, label="Variations",
                info="Not used for the combinations, or for a control with named options.",
            )
            made["sweep"] = gr.Dropdown(
                [(label, name) for name, (label, _, _) in SWEEPS.items()], value="rhythm.share",
                label="The control that changes in steps", visible=False,
            )
            with gr.Row():
                made["sweep_from"] = gr.Number(0, label="From", min_width=100, visible=False)
                made["sweep_to"] = gr.Number(1, label="To", min_width=100, visible=False)
        with gr.Column(min_width=300), gr.Group():
            gr.Markdown("### Project\nAll tracks and mixes share these.", container=True)
            with gr.Row():
                made["tempo"] = gr.Number(
                    0, minimum=0, label="Project tempo (BPM)", min_width=130,
                    info="The one grid of all results. 0 takes the first source tempo, or 120 if "
                    "neither recording has a tempo.",
                )
                made["bars"] = gr.Number(
                    0, precision=0, minimum=0, label="Bars", min_width=100, info="0 is automatic."
                )
                made["seed"] = gr.Number(
                    0, precision=0, minimum=0, label="Seed", min_width=100,
                    info="The same seed gives the same results.",
                )
            made["levels"] = gr.Dropdown(
                [(text, key) for key, text in LEVELS.items()], value=start["levels"],
                label="Balance of the recordings",
            )
            made["room"] = gr.Slider(
                0, 1, start["room"], step=0.05, label="Make room (only for listening)",
                info="Lets a covered track be heard in the mix that you play. The separate tracks "
                "and the Audacity project are not changed, so they do not add up to this mix. "
                "0 is off.",
            )
            made["rate"] = gr.Dropdown(
                [("The highest of the recordings", 0), ("44100", 44100), ("48000", 48000),
                 ("96000", 96000)], value=0, label="Samples per second",
            )
    return made


def interaction_tab(work: Path, numbers: itertools.count) -> None:
    """Draw the tab and join its parts."""
    plain = RecordingSettings()
    apply_recipe(plain, "plain")
    start_settings = InteractionSettings()
    apply_preset(start_settings, "all")
    start = start_settings.values()
    recipes: list[dict[str, gr.components.Component]] = []
    volumes, fields, states, viewers = [], [], [], []

    def reader(index):
        """A function that reads the controls of one recording, and the seed."""
        def read(values, excluded=()):
            names = [*recipes[index], "seed"]
            return session.slice_settings(dict(zip(names, values)), tuple(excluded))
        return read

    readers = [reader(i) for i in range(COUNT)]
    steps = [source_steps(work, numbers, read) for read in readers]

    gr.Markdown(
        "Load two recordings, A and B. Each is cut and ordered with its own settings. Then they "
        "act on each other in up to four ways. You get one new track for each recording, and the "
        "mix. In every interaction one recording **leads** and the other **follows**."
    )
    with gr.Row():
        for i in range(COUNT):
            label = LABELS[i]
            with gr.Column(min_width=440):
                gr.Markdown(f"## Recording {label}")
                fields.append(source_inputs())
                viewers.append(piece_viewer(
                    f"Choose a sound file for {label}.", f"pieces-{label.lower()}"
                ))
                recipe = gr.Dropdown(
                    [(PLAIN, "plain"), *((p.label, name) for name, p in PRESETS.items())],
                    value="plain", label=f"What to do with {label} before the interaction",
                    info="This fills in the controls below. You can change all of them.",
                )
                recipes.append(recipe_controls(plain.values(), open_first=False))
                volumes.append(gr.Slider(
                    -60, 24, 0, step=0.5, label=f"Volume of track {label} (decibels)"
                ))
                recipe.input(
                    lambda name, i=i: _filled(name, list(recipes[i])),
                    recipe, list(recipes[i].values()), show_progress="hidden",
                )
    gr.Markdown("## How they act on each other")
    preset = gr.Dropdown(
        [(p.label, name) for name, p in PRESETS_BETWEEN.items()], value="all",
        label="Starting point", info="This fills in all interactions. You can change everything.",
    )
    preset_help = gr.Markdown(PRESETS_BETWEEN["all"].help)
    between = _interaction_controls(start)
    project = _project_controls(start)
    fmt = gr.Radio(
        list(Audio.FORMATS), value="wav", label="File format",
        info="MP3 adds a short silence, so MP3 files do not repeat cleanly or line up exactly.",
    )
    with gr.Row():
        make_button = gr.Button("Make variations", variant="primary")
        again_button = gr.Button("Make different ones (next seed)")
    set_state, status = results_area()

    seed = project["seed"]
    for i in range(COUNT):
        states.append(connect_source(
            steps[i], fields[i], *viewers[i], {**recipes[i], "seed": seed}, seed
        ))
    common = {**between, **project}
    sizes = [len(r) for r in recipes]

    def use_interaction_preset(name):
        settings = InteractionSettings()
        apply_preset(settings, name)
        values = settings.values()
        return [PRESETS_BETWEEN[name].help, *(values[key] for key in between)]

    def show_sweep(compare, name):
        _, low, high = SWEEPS[name]
        on, numeric = compare == "sweep", low is not None
        return (
            gr.update(visible=on),
            gr.update(visible=on and numeric, value=low if numeric else 0),
            gr.update(visible=on and numeric, value=high if numeric else 1),
        )

    def make_interaction(preset, fmt, *inputs):
        yield gr.skip(), "**Making variations.** This can take half a minute."
        try:
            with explained():
                values = iter(inputs)
                shared = {name: next(values) for name in common}
                sets, own = [], []
                for i in range(COUNT):
                    opened, excluded = next(values), next(values)
                    part = tuple(next(values) for _ in fields[i].part)
                    recipe = [next(values) for _ in range(sizes[i])]
                    settings = readers[i]([*recipe, shared["seed"]], excluded)
                    check_open(opened, part, settings, LABELS[i])
                    sets.append(opened.pieces)
                    own.append(settings)
                settings = session.interaction_settings(shared, own, list(values))
                made = session.make_interaction_set(sets, settings, fmt, work, preset)
        except gr.Error:
            yield gr.skip(), ""
            raise
        yield made, ""

    preset.input(
        use_interaction_preset, preset, [preset_help, *between.values()], show_progress="hidden"
    )
    sweeping = [project["sweep"], project["sweep_from"], project["sweep_to"]]
    gr.on(
        [project["compare"].input, project["sweep"].input], show_sweep,
        [project["compare"], project["sweep"]], sweeping, show_progress="hidden",
    )
    inputs = [preset, fmt, *common.values()]
    for i in range(COUNT):
        inputs += [states[i].opened, states[i].excluded, *fields[i].part, *recipes[i].values()]
    making = dict(
        fn=make_interaction, inputs=[*inputs, *volumes], outputs=[set_state, status],
        show_progress="hidden",
    )
    make_button.click(**making, **SOURCE_QUEUE)
    chain = again_button.click(
        lambda number: int(number or 0) + 1, seed, seed, show_progress="hidden"
    )
    for state in states:
        chain = chain.then(**state.recutting)
    chain.then(**making, **SOURCE_QUEUE)


def _filled(name: str, names: list[str]) -> list:
    recording = RecordingSettings()
    apply_recipe(recording, name)
    return fill_recipe(recording.values(), names)


__all__ = ["COUNT", "SWEEPS", "interaction_tab"]
