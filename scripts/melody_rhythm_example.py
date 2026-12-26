"""Example: melodies and rhythms from three generators.

This script makes four short sound files in the ``audio/``
folder (which git ignores):

1. ``euclid_tresillo.wav``: a Euclidean rhythm, 3 beats
   spread over 8 steps, on one pitch.
2. ``lsystem_melody.wav``: a melody read from an L-system,
   on the major pentatonic scale.
3. ``tone_graph_walk.wav``: a random walk through a small
   graph of pitches.
4. ``graph_over_euclid.wav``: the tone-graph melody played
   in the Euclidean rhythm 5-over-8, mixed with the 3-over-8
   rhythm an octave lower.

Run it from the project's top folder with:

    uv run python -m scripts.melody_rhythm_example

(``-m`` makes Python find the ``ession`` folder, because the
project is not installed as a package.)
"""

from ession import (
    Audio,
    EuclideanRhythm,
    LSystem,
    Oscillator,
    Sequence,
    ToneGraph,
)
from ession.generators.lsystem import PENTATONIC_SCALE

TEMPO = 100

# 1. Euclidean rhythm ------------------------------------------------
tresillo = EuclideanRhythm(pulses=3, steps=8)
print(repr(tresillo))
audio = tresillo.generate_audio(
    cycles=4,
    pitch="C3",
    tempo=TEMPO,
    oscillator=Oscillator("triangle", release=0.05),
)
audio.normalize().write("audio/euclid_tresillo.wav")
print(f"  Wrote audio/euclid_tresillo.wav ({audio.duration:.2f} s)")

# 2. L-system melody ------------------------------------------------
# "X" is only a placeholder that grows; it is not played.
# Brackets make the melody wander and then return.
lsys = LSystem(
    axiom="X",
    rules={"X": "F[+X][-/X]*F", "F": "F+"},
)
print(repr(lsys))
print(f"  Text after 3 rounds: {lsys.expand(3)}")
audio = lsys.generate_audio(
    iterations=3,
    start_pitch="C4",
    scale=PENTATONIC_SCALE,
    duration=0.5,
    max_notes=64,
    tempo=TEMPO,
    oscillator=Oscillator("sine", release=0.02),
)
audio.normalize().write("audio/lsystem_melody.wav")
print(f"  Wrote audio/lsystem_melody.wav ({audio.duration:.2f} s)")

# 3. Tone graph random walk -----------------------------------------
graph = ToneGraph(
    [
        ("A3", "C4", 3), ("A3", "E4", 1),
        ("C4", "D4", 2), ("C4", "A3", 1),
        ("D4", "E4", 2), ("D4", "C4", 1),
        ("E4", "G4", 1), ("E4", "A3", 2), ("E4", None, 1),
        ("G4", "E4", 2), ("G4", "A4", 1),
        ("A4", "G4", 1), ("A4", "E4", 1),
        (None, "A3", 1),
    ],
    seed=7,
)
print(repr(graph))
print(f"  Shortest path A3 -> A4: {graph.shortest_path('A3', 'A4')}")
print(f"  Most likely path A3 -> A4: {graph.most_likely_path('A3', 'A4')}")
walk = graph.random_walk(24, start="A3")
print(f"  Random walk: {walk}")
# Render the same walk that was printed above.
audio = Sequence(
    graph.path_to_notes(walk, duration=0.5),
    tempo=TEMPO,
    oscillator=Oscillator("sawtooth", attack=0.01, release=0.05),
).render()
audio.normalize(0.8).write("audio/tone_graph_walk.wav")
print(f"  Wrote audio/tone_graph_walk.wav ({audio.duration:.2f} s)")

# 4. Combine: tone-graph melody in a Euclidean rhythm ---------------
melody_rhythm = EuclideanRhythm(pulses=5, steps=8)
bass_rhythm = EuclideanRhythm(pulses=3, steps=8)
melody = melody_rhythm.generate_audio(
    cycles=4,
    pitch=walk,  # beats take the walk's pitches in order; None is a silent beat
    tempo=TEMPO,
    oscillator=Oscillator("sine", release=0.03),
)
bass = bass_rhythm.generate_audio(
    cycles=4,
    pitch=["A2", "A2", "E2"],
    tempo=TEMPO,
    oscillator=Oscillator("triangle", release=0.05),
)
audio = Audio.mix(melody, bass).normalize()
audio.write("audio/graph_over_euclid.wav")
print(f"  Wrote audio/graph_over_euclid.wav ({audio.duration:.2f} s)")
