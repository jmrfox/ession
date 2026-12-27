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
| `Audio` | Holds mono or stereo samples and the file's text tags (title, artist, comment). Reads and writes WAV, FLAC and MP3 files, normalizes (scales so the loudest sample reaches a chosen level), trims, joins clips end to end (`concatenate`), layers clips on top of each other (`mix`) and plots the waveform. |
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
| `ession.looplab` | The loop lab: turns one recording into loops in two styles, breakbeat and hard industrial techno, each as aligned layers and a rough mix (see below). |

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

# Stereo sound traced out by the Lorenz system.
lorenz = LorenzAttractor(dt=1 / 44100)
lorenz.to_stereo(duration=2.0).write("audio/lorenz.wav")

# Short high blips scattered at random moments, about 15 per second.
blip = Oscillator("sine", attack=0.002, release=0.01).generate(880, 0.05)
cloud = PoissonProcess(rate=15, seed=3).scatter_sound(blip, duration=3.0)
cloud.normalize(0.9)

# Layer the blips over a mono Lorenz drone. Mixed clips must have the
# same number of channels, so the drone uses to_audio (mono), not to_stereo.
drone = LorenzAttractor(dt=1 / 44100).to_audio(duration=3.0)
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
an L-system's text can grow very fast, so use few `iterations` (or set
`max_notes`).

### The loop lab: loops to layer in Audacity

The loop lab takes one sound file (WAV, FLAC or MP3) and writes several
loops from it in one command:

```sh
uv run scripts/loop_lab.py my_sample.wav
```

The files go into `audio/loops/my_sample/` (choose another folder with
`--out`). Open `index.html` in that folder to play every variation in a
browser.

What it does:

1. **Analysis.** It finds the *hits* (moments where the sound suddenly
   gets louder, such as drum strokes) and sorts each one into low (kicks,
   bass), middle (snares and most other sounds) or high (hi-hats, hiss)
   by where its energy sits in pitch. It also guesses the tempo. The guess
   can be off by a factor of two, so each style doubles or halves it into
   its own range (breakbeat 120 to 180 BPM, techno 130 to 160 BPM);
   `--tempo` sets the tempo by hand. Whichever way the tempo is chosen,
   the loops really play at a slightly different tempo, less than 0.05%
   away (the reason is under **Loops** below). For example, 145 BPM at
   44,100 samples per second becomes 145.0022 BPM, and 160.8 BPM becomes
   160.7924 BPM. To make the grid of Audacity or another music program
   (a *DAW*, digital audio workstation) match the loops exactly, type in
   this exact tempo, not the one in the file name. The command prints it,
   the listening page shows it, and `loops.json` records it as
   `tempo_exact`. It equals 15 × sample rate ÷ samples per sixteenth note.
   A source with fewer than four clear
   hits, such as a drone, is treated as a texture: no tempo is guessed,
   the style's default tempo is used (140 or 145 BPM), and the percussion
   is cut from the source's loudest moments.
2. **Loops.** Each loop lasts exactly a whole number of bars (4 by
   default). To make that possible, one sixteenth note is rounded to a
   whole number of samples, and everything else is built from whole
   sixteenths. So every hit lands exactly on a sample, timing errors
   never add up on repeat, and loops of 4, 8 or 16 bars at the same
   tempo stay in line in Audacity however often they repeat. The cost
   is the small tempo difference described under **Analysis** above.
   Sound that runs past the end, such as a reverb tail,
   is wrapped around to the start, so the loop repeats without a click.
   The variations use different parts of the source for their texture; a
   short source has few parts, so the same part then starts at another
   bar or beat.
   Breakbeat uses patterns loosely after classic funk breaks, with swing;
   techno uses a steady kick on every beat. The techno kick is
   **synthesized** (a sine wave falling in pitch, tuned to the source's
   strongest low frequency and distorted), with the attack of one of the
   source's low hits layered on top when there is one. Its rumbling tail
   is the kick's own reverb, distorted, darkened and pushed down at each
   kick; it takes turns between four rhythms (swell, rolling,
   offbeat and gallop). All other sounds come from the source.
3. **Output.** Each variation is written as three layers of exactly the
   same length (`low`, `perc` and `texture`) and a rough `mix`. Import
   the layers into Audacity at time zero and they line up; at full
   volume together they make the mix. No WAV or FLAC file goes above
   -1 dBFS (about 0.89 of full scale), so nothing clips; MP3 encoding
   changes the peaks a little (0.95 was measured). File names carry the style,
   tempo and variation, for example `techno_145bpm_v2_low.wav`.
   `loops.json` records the analysis and every choice that was made.
   Every file also gets the source file's `artist` and `comment` tags
   (Freesound puts its credit line there) and its own name as `title`.

Settings, each from 0 to 1:

- `--density` (default 0.5): how many optional hits play. Raising it only
  adds hits; it never swaps them for others.
- `--destruction` (default 0.3): how harsh. It raises distortion, bit
  and sample-rate reduction (coarser, grittier sound) and resonant
  feedback (a very short echo fed back into itself, so it rings at a
  pitch tuned to the source). Part of the original rise and fall in
  loudness is put back afterwards, so harsh loops keep their rhythm.
- `--drift` (default 0): how much the loop changes from bar to bar. With
  drift the loop is 8 bars long (or 16 with `--bars 16`); the changes
  grow towards the middle and fade out towards the end, so the loop
  still joins up. With 0, every bar of the drums is the same; the
  texture can still last several bars before it repeats.

Other options: `--style breakbeat`, `--style techno` or `--style both`
(the default); `--variations` (default 4 per style); `--seed` (the same
seed, settings and file always give the same loops); `--format wav`
(the default), `flac` or `mp3`. MP3 files carry a short silence at the
start and end, so MP3 loops do not repeat seamlessly; use WAV or FLAC
for loops.

Randomness only chooses between musical options (which pattern, which
hit plays which part, which bars change with drift); it is never the
sound itself. If the percussion and texture still end up mostly shapeless
noise, the command warns; this is measured by *spectral flatness*, which
is near 0 for a clear tone and about 0.56 for white noise, and the
warning starts at 0.25. The measure can miss noise from a
destruction of about 0.3 upwards, so the command also says when the source itself is noise.

The command stops with a message if the source is missing, silent,
damaged, shorter than 0.05 seconds or has more than two channels.

Limitations: the band sorting is rough (a kick with a loud click can
land in the middle band); a phase vocoder stretches the texture to the
tempo, which smears sharp attacks; the first run takes about ten
seconds longer while librosa prepares itself; and the tests check
numbers (lengths, alignment, levels, formats, repeatability), not
whether the loops sound good.

### The loop lab in your browser

The same loop lab can be used as a page in the browser, without typing
settings in a terminal. This one command starts it and opens the page:

```sh
uv run scripts/loop_lab_gui.py
```

Drop in a WAV, FLAC or MP3 file (or type its path), press **Make
variations**, listen to each mix and its layers, mark the ones you like,
and press **Save favourites**. They are saved in `audio/favourites/`
unless you choose another folder, and earlier saves are never overwritten.
Loops that you do not save are deleted when you stop the program with
Ctrl+C in the terminal. The page is only reachable from your own
computer. The [guide page](docs/15-loop-lab-page.md) explains every
control. The page is built with [Gradio](https://www.gradio.app), a
library that makes web pages from Python.

### Example scripts in `scripts/`

- `example_1.py` renders a repeated two-chord pattern.
- `example_generators.py` writes one sound file from every generator.
- `grain_cloud.py` turns a recording into a grain cloud (see above).
- `melody_rhythm_example.py` writes Euclidean rhythm, L-system and tone
  graph examples (see above).
- `loop_lab.py` turns one sound file into loops (see above).
- `loop_lab_gui.py` opens the loop lab as a page in the browser (see above).
- `chop_audio.py`, `extract_dynamic_samples.py` and
  `generate_from_sample.py` work on an audio file you give them. Run any of
  them with `--help` to see how, for example
  `uv run scripts/chop_audio.py --help`.

## Running the tests

The automated tests live in `tests/` and use
[pytest](https://docs.pytest.org). Run them all with:

```sh
uv run pytest
```

Add `-v` to see each test's name. The tests check numbers, such as the pitch
of a generated tone, the length of a rendered melody or the known first rows
of a cellular automaton. They cannot tell whether something sounds good, so
listening is still needed after changes to how sound is made. The tests write
temporary files only into pytest's own temporary folders, never into this
project.

## Known limitations

- `CellularAutomaton.to_spectral` warns with SciPy's "NOLA condition failed"
  message when used with its default settings (width 256, hop length 512).
  With those settings each frame is shorter than the gap between frames, so
  the result has short silent gaps. A hop length smaller than the width, for
  example `hop_length=width // 4`, avoids this.
- `BrownianMotion.to_control` squashes an unbounded random walk into a range.
  Over long runs the walk drifts far from zero, so the control signal sticks
  at the top or bottom of the range. `OrnsteinUhlenbeck.to_control` does not
  have this problem.
- In `Sequence.render`, a `repeat` of 0 or less plays the sequence once.
