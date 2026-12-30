# ession

`ession` is a Python library for making sound with code. It builds tones from
simple waveforms, arranges them into melodies, and generates sound and control
signals from mathematical processes: Markov chains, random walks, cellular
automata and chaotic systems. Everything it produces is an `Audio` object that
holds the samples as a [NumPy](https://numpy.org) array and can be written to a
WAV file.

A few terms used below:

- A **sample** is one number that gives the height of the sound wave at one
  instant. The **sample rate** is how many samples make up one second (44,100
  by default, the rate used on CDs).
- **Mono** sound has one channel; **stereo** has two (left and right).
- A **control signal** is a slowly changing series of numbers that is meant
  to steer a setting of the sound, such as volume or pitch, rather than to be
  heard directly.

For a full explanation of every feature, with the mathematics and examples, see
[the ession guide](docs/README.md).

## Installing

The project uses [uv](https://docs.astral.sh/uv/), a tool that manages Python
and the packages a project needs. With uv installed, run this in the project
folder:

```sh
uv sync
```

This creates a private Python environment in `.venv/`, installs the libraries
`ession` depends on, and installs `ession` itself so that scripts and tests
can import it. The project needs Python 3.12 or newer; uv downloads it if
necessary.

## What is in the library

| Part | What it does |
| --- | --- |
| `Audio` | Holds mono or stereo samples and the file's text tags (title, artist, comment). Reads WAV, FLAC, MP3, M4A, OGG, AIFF and some other files, writes WAV, FLAC and MP3 files, normalizes (scales so the loudest sample reaches a chosen level), trims, joins clips end to end (`concatenate`), layers clips on top of each other (`mix`) and plots the waveform. |
| `Note`, `rest` | One sound event: a pitch (in hertz, or a name such as `"C#4"`), a duration and an amplitude (loudness from 0 to 1). A rest is a silent note. |
| `note_to_freq`, `parse_pitch` | Convert note names to frequencies in hertz. `A4` is 440 Hz. |
| `Oscillator` | Turns a frequency and a duration into sound, using a sine, square, sawtooth or triangle wave or your own function. It fades each tone in and out over a few milliseconds to avoid clicks. |
| `Sequence` | Plays a list of notes one after another at a tempo given in beats per minute. |
| `MarkovChain` | Picks each next pitch at random, with chances that depend on the current pitch. It can learn those chances from an example melody. |
| `BrownianMotion`, `OrnsteinUhlenbeck` | Random walks. Brownian motion wanders freely; Ornstein-Uhlenbeck is pulled back toward a central value. Both give audio or control signals. |
| `PoissonProcess` | Produces events at random moments with a chosen average rate, as clicks or as copies of a sound scattered in time. |
| `CellularAutomaton` | A row of on/off cells that is updated by a simple rule (Wolfram's rules 0 to 255). The grid of rows becomes a waveform, a spectrogram (a picture of which frequencies sound when) that is turned into sound, or a rhythm. |
| `LogisticMap`, `LorenzAttractor` | Chaotic systems: simple formulas whose output never settles into a repeating pattern for some settings. They give audio or control signals; the Lorenz system can also give stereo. |
| `GrainCloud` | Granular synthesis: cuts very short pieces ("grains", usually 1 to 100 milliseconds) from a recording and scatters them into a new stereo texture. Grain length, pitch, where in the recording grains come from, grains per second and left-right placement can each be fixed or random within a range. A seed makes the result repeatable. |
| `EuclideanRhythm`, `bjorklund` | Spread a number of beats as evenly as possible over a number of steps (3 over 8 gives `x..x..x.`), using the Bjorklund algorithm. Beats become notes and the other steps become rests. A list of pitches can be laid over the beats. |
| `LSystem` | Rewrites a short text again and again with rules, so it grows in a self-similar (fractal) way, then reads it as a melody: play a note or rest, step up or down a scale, make notes longer or shorter, and return to an earlier pitch. |
| `ToneGraph` | A network of pitches joined by one-way, weighted arrows. Makes melodies by a random walk (heavier arrows are more likely), the shortest or most likely route between two pitches, or an Eulerian path (a route that uses every arrow once). |
| `ession.looplab` | The loop lab: cuts one recording into pieces, puts them in a new order, optionally changes them, and writes the result as exact loops (see below). |
| `ession.kit` | Makes one Audacity project full of different sounds from a folder of recordings (see below). |
| `ession.audacity` | Writes an Audacity project from a list of tracks, with volume, left-right position and start time for each (see below). |

## Examples

Each example below is a complete script. Save it in the project folder, for
example as `my_sound.py`, and run it with `uv run my_sound.py`. The sound
files go into the `audio/` folder, which git ignores.

### A short melody

```python
from ession import Note, Oscillator, Sequence, rest

melody = Sequence(
    notes=[Note("C4", 1), Note("E4", 1), Note("G4", 1), rest(1)],
    tempo=120,  # beats per minute, so each beat lasts half a second
    oscillator=Oscillator("triangle"),
)
audio = melody.render(repeat=2)
print(audio)  # Audio(4.000s, 44100Hz, mono, 16-bit)
audio.write("audio/melody.wav")
```

### A melody chosen by a Markov chain

```python
from ession import MarkovChain

chain = MarkovChain(
    states=["C3", "E3", "G3", None],  # None is a rest
    transition_matrix=[
        [0.1, 0.5, 0.3, 0.1],  # chances of moving from C3 to each state
        [0.4, 0.1, 0.4, 0.1],
        [0.5, 0.3, 0.1, 0.1],
        [0.5, 0.2, 0.3, 0.0],
    ],
    seed=1,  # a fixed seed gives the same melody every time
)
print(chain.walk(8, start=0))
audio = chain.generate_audio(n_steps=16, duration=0.5, tempo=100)
audio.write("audio/markov.wav")
```

### Sound from chaos and chance

```python
from ession import (
    Audio,
    LorenzAttractor,
    Oscillator,
    PoissonProcess,
)

# Stereo sound traced out by the Lorenz system. The time step dt sets the
# pitch: 0.75 * 55 / 44100 gives a rough tone at about 55 Hz.
lorenz = LorenzAttractor(dt=0.75 * 55 / 44100)
lorenz.to_stereo(duration=2.0).write("audio/lorenz.wav")

# Short high blips scattered at random moments, about 15 per second.
blip = Oscillator("sine", attack=0.002, release=0.01).generate(880, 0.05)
cloud = PoissonProcess(rate=15, seed=3).scatter_sound(blip, duration=3.0)
cloud.normalize(0.9)

# Layer the blips over a mono Lorenz drone. Mixed clips must have the
# same number of channels, so the drone uses to_audio (mono), not to_stereo.
drone = LorenzAttractor(dt=0.75 * 55 / 44100).to_audio(duration=3.0)
Audio.mix(drone, cloud, levels=[0.3, 0.7]).write("audio/mix.wav")
```

### A grain cloud from a recording

`GrainCloud` cuts grains from a recording and scatters them into a new
stereo texture. Each setting is either one number or a `(low, high)` range,
from which every grain picks its own value at random.

```python
from ession import Audio, GrainCloud

source = Audio.read("audio/example_1.wav")
cloud = GrainCloud(
    source,
    grain_length=(20, 80),  # milliseconds
    pitch=(-5, 5),          # semitones; 12 semitones is one octave
    position=(0.2, 0.6),    # where to read, from 0 (start) to 1 (end)
    density=60,             # average grains per second
    pan=(-0.8, 0.8),        # -1 is left, +1 is right
    seed=1,                 # the same seed gives the same result
)
cloud.render(duration=10.0).write("audio/cloud.wav")
```

A grain cloud can also be made from the command line with
`scripts/grain_cloud.py`:

```sh
uv run scripts/grain_cloud.py audio/example_1.wav audio/cloud.wav --duration 5 --grain-length 10 60 --pitch -5 5 --density 80 --seed 1
```

Pitch is changed by playing each grain faster or slower, like a tape, and a
stereo recording is mixed down to mono before grains are cut from it. Run the
script with `--help` to see every setting.

### Rhythms and melodies from rules

```python
from ession import Audio, EuclideanRhythm, LSystem, ToneGraph
from ession.generators.lsystem import PENTATONIC_SCALE

# A Euclidean rhythm: 3 beats spread over 8 steps.
tresillo = EuclideanRhythm(pulses=3, steps=8)
print(tresillo)  # x..x..x.
tresillo.generate_audio(cycles=4, pitch="C3").write("audio/tresillo.wav")

# An L-system melody. "X" only grows; F plays a note, + and - move
# up and down the scale, / halves note length, [ and ] save and return.
melody = LSystem(axiom="X", rules={"X": "F[+X][-/X]*F", "F": "F+"})
melody.generate_audio(
    iterations=3, start_pitch="C4", scale=PENTATONIC_SCALE, max_notes=64
).write("audio/lsystem.wav")

# A tone graph: arrows say which pitch may follow which, and weights
# say how likely each move is. None is a rest.
graph = ToneGraph(
    [
        ("A3", "C4", 3), ("A3", "E4", 1),
        ("C4", "D4", 2), ("C4", "A3", 1),
        ("D4", "E4", 2), ("E4", "A3", 2), ("E4", None, 1),
        (None, "A3", 1),
    ],
    seed=7,
)
print(graph.shortest_path("A3", "D4"))  # ['A3', 'C4', 'D4']
walk = graph.random_walk(20, start="A3")

# Play the walk's pitches on the beats of a 5-over-8 rhythm.
lead = EuclideanRhythm(5, 8).generate_audio(cycles=4, pitch=walk)
bass = EuclideanRhythm(3, 8).generate_audio(cycles=4, pitch="A2")
Audio.mix(lead, bass).normalize().write("audio/graph_over_rhythm.wav")
```

`scripts/melody_rhythm_example.py` is a longer version of this example. A
random walk stops early if it reaches a pitch with no arrows leaving it, and
an L-system's text can grow very fast, so use few `iterations`. The setting
`max_notes` limits how many notes are played, not how far the text grows.

### Song kits: from a folder of recordings to one Audacity project

```sh
uv run scripts/song_kit.py my_sounds
```

This listens to every sound file in the folder `my_sounds`, makes a varied set
of new sounds from them, and writes one project for Audacity (a free program
for mixing sound) into `audio/kits/my_sounds/`. The project holds drum loops,
percussion, bass lines, textures, single hits, transitions and recordings played
as instruments, each on a muted
track of its own. All of them have one tempo and last whole bars, so you can
move and layer them at once. Loops have 8 bars, with a small change halfway. No
setting is needed.
`--structure breakbeat` keeps the rhythm of the file with this word in its name
and lets it lead most other sounds. `--seed 2` makes another set from the same files, and
`--help` explains the other options. The page in the browser has a tab for this
too (see the next section). Up to eight of the loops also get a calm and an
intense version, for the quiet and the full parts of a song. [Page 21 of the guide](docs/21-song-kits.md)
explains what is in a kit and how the sounds are chosen. In the tab
**Play a kit** of the page you can hear the sounds of a finished kit together,
change them, and [write the chosen ones](docs/21-song-kits.md#playing-changing-and-writing-out-the-sounds)
into a new project.

### The loop lab: new loops from one recording

The loop lab cuts one sound file (WAV, FLAC, MP3, M4A and others) into pieces, plays the
pieces in a new order, and writes the results as loops. Everything you hear
comes from the recording. The easiest way to use it is the page in your
browser:

```sh
uv run scripts/loop_lab_gui.py
```

Drop in a file, choose what you want to do, press **Make variations**, mark
the loops you like, and press **Save favourites**. The page shows where the
recording is cut. Click a piece to hear it, and exclude pieces that you do not
want. The page is only reachable from your own computer. Loops that you do not
save are deleted when you stop the program with Ctrl+C in the terminal. The page
is built with [Gradio](https://www.gradio.app), a library that makes web pages
from Python. [Page 16 of the guide](docs/16-loop-lab-page.md) explains every
part of it.

There are three separate choices:

1. **How to cut:** at hits (moments where the sound suddenly gets louder), at
   loudness changes, into pieces of equal energy, at notes, on the beat grid,
   into equal pieces, or into grains (very short pieces).
2. **How to order:** close to the original with a chosen amount of change,
   shuffled, by similarity, with a Euclidean pattern, an L-system or a tone
   graph, or with a Markov chain that learned which kind of piece followed
   which.
3. **What to do to each piece:** nothing by default. Twelve effects, such as
   pitch, reverse and distortion, each have a chance and an amount.

The same can be done with one command:

```sh
uv run scripts/loop_lab.py my_break.wav --preset hits
```

| Preset | Use |
| --- | --- |
| `rearrange` (the default) | cut a drum loop on the beat grid and exchange some of the pieces |
| `hits` | cut a drum loop into one piece per hit and play them in a new order |
| `bass` | cut a bass line at its notes and make a new line |
| `oneshot` | make percussion from one single sound |
| `texture` | make a track from grains of an unstructured sound |

`--set NAME=VALUE` changes any setting, for example `--set
order.method=markov` or `--set chance.reverse=0.2`. `--list-settings` prints
them all, and `--help` explains the other options. The files go into
`audio/loops/my_break/`, or the folder given with `--out`. Open `index.html`
there to listen. `loops.json` records every setting and the order of the
pieces. Every sound file keeps the `artist` and `comment` tags of the source,
where Freesound puts its credit line.

Each loop lasts exactly a whole number of bars. For this, one sixteenth note is
rounded to a whole number of samples, so the real tempo differs slightly from
the requested one (by less than 0.05% at usual tempos). To make the grid of
Audacity or another music program match, type in the **exact tempo** that the
program shows. Sound that runs past the end is wrapped around to the start, so
loops repeat without a click. MP3 files are the exception, because they carry a
short silence at both ends.

Limitations: a measured tempo can be wrong, most often by a factor of two, so
set it by hand if you know it. Soft hits in a dense recording are missed. Pitch
detection fails for noise, drums and chords; the program says for how many
pieces it failed, and never moves those within the key. The tests check numbers
such as lengths, cut points and spectra, and not whether a loop sounds good.
[Page 15 of the guide](docs/15-loop-lab.md) explains the methods and their
mathematics.

The older automatic drum kit, with fixed drum roles and a synthesized techno
kick, is still in development. It is a separate command, `uv run
scripts/loop_lab.py --auto-kit my_sample.wav`, and a closed section at the
bottom of the page's settings. See [page 17](docs/17-auto-kit.md).

### Two recordings that act on each other

The second tab of the page, and the option `--interact` of the command, load
two recordings. Each is cut and ordered with its own settings. Then one can
play the rhythm of the other, its pieces can be replaced by the most similar
pieces of the other, and its loudness can lower or raise the other. It can
also be **imprinted** on the other: its rhythm and its changing tone colour
then shape the sound of the other, for example an alarm that speaks with the
tone colour of a breakbeat ([page 20](docs/20-imprinting.md)). The result
is one new track for each recording and the mix, all with one tempo, one sample
rate and exactly the same length:

```sh
uv run scripts/loop_lab.py --interact drums.wav machine.wav --compare interactions
```

This makes every combination of rhythm, matching and loudness control, so that you can compare
them. `--sweep rhythm.share 0 1` changes one control in steps instead. A
recording may have a steady tempo, a tempo that drifts, or none. The program
suggests one of the three, and you decide. The suggestion can be wrong, above
all for blurred recordings. The command line accepts up to eight recordings.

Other settings leave out weak hits, shorten overlapping sounds, and make each
recording harsher or softer. If one recording covers another, `--set room=0.5`
lets you hear both in the mix. This is only for listening and does not change
the separate tracks. All of these settings are off at first.
[Page 18 of the guide](docs/18-two-recordings.md) explains the controls and
their mathematics.

### An Audacity project from a set of sounds

[Audacity](https://www.audacityteam.org) is a free program for editing and
mixing sound. ession can write a project file for it, with one named track for
each sound. ession does not control Audacity: you open the file yourself.

After you have listened to the variations of the loop lab, choose one by its
number:

```sh
uv run scripts/loop_lab.py --audacity audio/loops/drums_machine --choose 2
```

On the page, tick **Also save an Audacity project** before you save your
favourites. From your own code, `write_project` in `ession.audacity` takes any
list of tracks. The file ends in `.aup3`. Audacity 3.7 opens it directly, and
Audacity 4 first makes a converted copy. Older versions cannot open it.
[Page 19 of the guide](docs/19-audacity-projects.md) explains the details.

### Example scripts in `scripts/`

- `example_1.py` renders a repeated two-chord pattern.
- `example_generators.py` writes one sound file from every generator.
- `grain_cloud.py` turns a recording into a grain cloud (see above).
- `melody_rhythm_example.py` writes Euclidean rhythm, L-system and tone
  graph examples (see above).
- `loop_lab.py` cuts one sound file into pieces and makes new loops, or lets
  several act on each other (see above).
- `song_kit.py` makes an Audacity project from a folder of recordings (see
  above).
- `loop_lab_gui.py` opens the loop lab as a page in the browser (see above).
- `chop_audio.py`, `extract_dynamic_samples.py` and
  `generate_from_sample.py` work on an audio file you give them. Run any of
  them with `--help` to see how, for example
  `uv run scripts/chop_audio.py --help`.

## Running the tests

The automated tests live in `tests/` and use
[pytest](https://docs.pytest.org). While you work, run only the tests for the
part that you change, for example:

```sh
uv run pytest tests/test_kit.py
uv run pytest tests/test_kit.py -k structural
```

`-k` chooses the tests with this word in their names. This command runs the
whole set in eight processes side by side:

```sh
uv run pytest -n 8 --dist worksteal
```

`-n` is the number of processes. Use at most as many as the computer has
processor cores. With `--dist worksteal`, a process that has finished its share
takes over tests from the others. The first run after an installation takes
about a minute longer, because some functions of the package librosa are
translated into machine code and stored. Runs that start at the same moment
wait for this.

Rules for the tests:

- During work, run only the tests for the part that is being changed.
- The full set runs once for each version. The orchestrator (the person or
  agent who coordinates the work) runs it before merging, and not the agent
  who builds the change.
- Add a test only for behaviour that a user would notice, or for a fault that
  really happened.
- Do not try every combination of several settings. Choose a few in which every
  single value occurs.
- Making a song kit is slow. Use one of the small kits that the tests in
  `tests/test_kit.py` share, if possible. The helper `shared` in
  `tests/conftest.py` makes something once for all processes of a run.

Add `-v` to see each test's name. The tests check numbers, such as the pitch
of a generated tone, the length of a rendered melody or the known first rows
of a cellular automaton. They cannot tell whether something sounds good, so
listening is still needed after changes to how sound is made. The tests write
temporary files only into pytest's own temporary folders, never into this
project.

## Known limitations

- `CellularAutomaton` with rule 60, 90 or 102 dies out if the width is a power
  of two, such as 256. The default width, 257, avoids this.
- `BrownianMotion.to_control` and `OrnsteinUhlenbeck.to_control` stretch the
  whole signal to fill the range, so signals of different lengths are
  stretched differently.
- In `Sequence.render`, a `repeat` of 0 or less plays the sequence once.
