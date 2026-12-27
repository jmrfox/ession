# 13. Working with recordings

Previous: [Chaos](12-chaos.md) · [Index](README.md) · Next: [Harsh but organized](14-harsh-but-organized.md)

This page covers the smaller command-line scripts that start from a sound file, and shows how to place recorded clips on a beat grid. The largest script, which makes finished loops, has [its own page](15-loop-lab.md). Every script reads a file that you name and writes its results to other files. **Limitation:** `chop_audio.py`, `generate_from_sample.py` and `grain_cloud.py` replace existing files without asking. The one exception is that `grain_cloud.py`, where you choose the output name, refuses to replace the recording that it reads. Run each one from the project folder, and add `--help` to see all settings.

## Cutting a loop into equal pieces: `chop_audio.py`

**The idea.** Cutting a drum loop into equal pieces and playing them in a new order is the basic technique of breakbeat music.

```sh
uv run scripts/chop_audio.py audio/example_1.wav 16
```

This writes 16 files to `audio/example_1/`. With $K$ pieces of a clip that lasts $d$ seconds, piece $i$ (counting from 0) runs from $i d / K$ to $(i + 1) d / K$. The pieces join without gaps. Running it again replaces files with the same names. If you ask for fewer pieces the second time, the extra files from the first time stay in the folder.

**Limitation:** the pieces are musical steps only if the file is an exact loop. A one-bar loop cut into 16 gives sixteenth notes. A file with silence at the start or a cut-off end gives pieces that drift away from the beat, so trim it first.

**Limitation:** the script does not look for drum hits, and it adds no fades. A cut in the middle of a loud wave can click when pieces are played in a new order.

## Finding lively moments: `extract_dynamic_samples.py`

**The idea.** Let the computer listen through a whole song and pull out a few excerpts in which the loudness changes a lot.

```sh
uv run scripts/extract_dynamic_samples.py audio/example_1.wav 4 0.5
```

This asks for 4 excerpts of 0.5 seconds each. They are written to a new folder each time (`audio/example_1_samples/`, then `_samples_2`, and so on).

**The mathematics.** An excerpt is divided into frames of 1,024 samples (23 milliseconds at 44,100 samples per second). For each frame $j$, the script computes the RMS level $R_j$ (see [page 1](01-audio-basics.md#level-normalizing-and-decibels)). The score of the excerpt is

$$\max_j R_j - \min_j R_j.$$

The script scores excerpts that start every quarter of an excerpt length. It then takes the best one, skips all that overlap it, takes the next best, and so on. This is a **greedy** method: each choice is the best at that moment, but the whole set is not guaranteed to have the highest possible total.

**Limitation:** the score rewards one loud hit next to near-silence. It does not measure rhythm or musical interest. It also depends on level, so loud parts of a song are preferred to quiet ones. Excerpts shorter than two frames all score 0. The excerpts do not start on beats.

## Applying generators to a file: `generate_from_sample.py`

This script makes up to six new versions of a file, one per method. It writes them to `audio/example_1_generated/`, named after the input file.

```sh
uv run scripts/generate_from_sample.py audio/example_1.wav -g poisson lorenz --duration 4 --seed 1
```

`ca` and `logistic` work in steps of a sixteenth note. Set `--tempo` to the tempo of your file so that the steps fit it; the default is 120. **Limitation:** the script does not detect the tempo, and it counts the steps from the start of the file.

| Name | What it does | What to expect |
| --- | --- | --- |
| `poisson` | Scatters copies of the whole file at 4 copies per second on average ([page 9](09-poisson-events.md)). | A dense pile-up if the file is longer than about a second. It works best on short clips. |
| `brownian` | Multiplies the file by a Brownian control signal, one step per sample ([page 10](10-random-walks.md)). | The volume drifts. It reaches silence once and full level once, and wanders in between. In ten 4-second tests, it was within 1% of either end for about 0.1% of the time. |
| `lorenz` | Moves the sound between left and right, following $x$ of the Lorenz system at about 1.3 loops per second ([page 12](12-chaos.md)). | Clear, irregular movement. The file is made mono first. The panning is not constant-power, so the sound is weaker when it is in the centre. |
| `ca` | Switches the file on and off with the cells of rule 30 on a ring of 16 cells ([page 11](11-cellular-automata.md)). Each cell lasts one step, so each generation is one bar. The switching is smoothed over 5 milliseconds. | A chopped rhythm that changes from bar to bar. With the default seed, the first two bars are `x..x...xxx...xx.` and `xxxxx.xx..x.xx..`. The first step is always on. |
| `logistic` | Plays each step at a new speed. A value $x$ of the logistic map with $r = 3.99$ ([page 12](12-chaos.md)) gives a change of $\mathrm{round}(24 x - 12)$ semitones, so the speed lies between half and double. | The pitch jumps on the grid in whole semitones, as if a hand changed the speed of a tape. **Limitation:** speed and pitch change together, so the rhythm inside the file no longer fits its old tempo. When the end of the file is reached it starts again, which can click. |
| `ou` | Mixes 60% of the file with 40% of an OU signal used as sound ([page 10](10-random-walks.md)). | With $\theta = 3$, most of the added signal is below the range of hearing. It mainly uses up level. |

The results have the same bit depth as the source.

## Making a texture: `grain_cloud.py`

See [page 5](05-grain-clouds.md) for the method and all settings.

```sh
uv run scripts/grain_cloud.py audio/example_1.wav audio/docs/13_cloud.wav --duration 4 --grain-length 10 40 --position 0.2 0.25 --density 120 --seed 1
```

## Placing clips on a beat grid

The library's `Sequence` plays only oscillator tones. To play recorded clips in a rhythm, compute the position of each step yourself. Let $T$ be the tempo and let a step be a sixteenth note. Step $s$ starts at sample

$$n_s = \mathrm{round}\left(s \cdot \frac{60}{4 T} f_s\right).$$

It is important to compute each position from $s$ and not by adding a rounded step length again and again. The rounding errors then never add up. [`Sequence`](03-notes-pitch-and-sequences.md#timing-and-loop-length) works in the same way.

```python
import numpy as np

from ession import Audio, EuclideanRhythm


def place(clip, pattern, tempo, bars=1, fade=0.003):
    """Play a clip on every true step of a pattern of sixteenth notes.

    Each hit stops when the next one starts, with a short fade at both
    ends of the clip to avoid clicks. The result is an exact loop.
    """
    sr = clip.sample_rate
    step = 60 / tempo / 4 * sr
    total = len(pattern) * bars
    out = np.zeros((round(total * step), clip.channels))
    hits = [s for s in range(total) if pattern[s % len(pattern)]]
    for s, following in zip(hits, hits[1:] + [total]):
        start, stop = round(s * step), round(following * step)
        piece = clip.data[: stop - start].copy()
        n = min(int(fade * sr), len(piece) // 2)
        ramp = np.linspace(0, 1, n)[:, np.newaxis]
        piece[:n] *= ramp
        piece[len(piece) - n :] *= ramp[::-1]
        out[start : start + len(piece)] += piece
    return Audio(out, sr, clip.bit_depth)


source = Audio.read("audio/example_1.wav")  # replace with your own hits
low = source.trim(2.25, 2.5)
high = source.trim(1.25, 1.35)

a = place(low, EuclideanRhythm(4, 16).pattern, tempo=140, bars=4)
b = place(high, EuclideanRhythm(7, 16, rotation=2).pattern, tempo=140, bars=4)
loop = Audio.mix(a, b, levels=[1.0, 0.7]).normalize(0.9)
loop.write("audio/docs/13_grid.wav")
print(len(loop), "samples;", 4 * 16 * 4725, "expected")
```

The fade-in of 3 milliseconds softens the attack of a drum slightly. If your clip already starts at silence, use `fade=0.0005`.

## Harsh but organized

- Take all layers from one recording: a hit for the kick, a chopped loop for the break, and a grain cloud for the background. They share a character, so the result holds together even when each layer is rough.
- Choose the material by ear, and let the rules arrange it. A generator cannot tell whether an excerpt is good.

## References

This page uses no outside sources. The descriptions come from the scripts themselves and from running them.
