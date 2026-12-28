# 15. The loop lab

Previous: [Structure](14-structure.md) · [Index](README.md) · Next: [The loop lab page](16-loop-lab-page.md)

## The idea

The **loop lab** (`ession.looplab`) cuts one recording into **pieces**, plays the pieces in a new order, and changes them only if you ask for it. Everything that you hear comes from your recording. No drum sound is added, and no piece is given a role such as kick or hi-hat.

You make three choices, and each is independent of the others:

1. **How to cut** the recording into pieces.
2. **How to order** the pieces in time.
3. **What to do** to each piece. The default is nothing.

```sh
uv run scripts/loop_lab.py my_break.wav --preset hits
```

Before all this, sound that is too low to be heard (below about 20 hertz, and a constant offset) is removed from the recording, because it misleads every measurement. [Page 18](18-two-recordings.md#sound-that-is-too-low-to-be-heard) explains this.

This page explains the mathematics of the choices. [Page 16](16-loop-lab-page.md) explains the same tool in the browser, where you can also hear single pieces and leave some out.

## Why a musician would use it

Cutting up a recording is one of the oldest methods of sample-based music. A program can try many orders quickly, so you can listen to a set of variations and keep the best. Five presets fill in the settings for common uses, and you can change every value afterwards.

| Preset | Use | Cut | Order |
| --- | --- | --- | --- |
| `rearrange` | a drum loop becomes a new drum loop | on the beat grid | the original, with half of the pieces exchanged |
| `hits` | a drum loop, one piece per hit | at hits | shuffled, in the rhythm of the recording |
| `bass` | a bass line becomes a new bass line | at notes | a Markov chain |
| `oneshot` | percussion from one single sound | equal energy, plus the whole sound | three Euclidean patterns |
| `texture` | a track from an unstructured sound | grains | a tone graph, in a repeating phrase |

![The same breakbeat cut in three ways, the weights of similar pieces, and a new order](figures/loop_lab.png)

## The mathematics of cutting

A cut gives a list of pieces. Piece $i$ holds the samples from $a_i$ up to $b_i$.

### At hits

A **hit** is a moment where the sound suddenly gets louder. Two tests must both pass:

1. The **onset strength** (how much the spectrum grows from one moment to the next, measured by librosa) has a local peak. It must exceed the average of its surroundings by $0.02 + 0.6 (1 - s)^2$ of the strongest onsets, where $s$ is the sensitivity from 0 to 1.
2. In at least one of four frequency bands (20–150, 150–800, 800–4,000 and above 4,000 Hz), the level rises by at least $4 + 12 (1 - s)$ decibels. Without this test, the small random peaks of noise and drones would count as hits.

A piece runs from its hit to the next one, so it keeps its whole tail. **Limitation:** if two hits ring at the same time, the tail of the first is part of the second piece, because the two cannot be separated by cutting. **Limitation:** soft hits in a dense recording are missed. I tested this with 40 synthetic loops of random tempo (70 to 190 BPM), sample rate, volume and hits, so that the right answers are known. At the default sensitivity, 88 of 522 hits were missed, almost all of them quieter hits that start while a louder one rings, and 22 cuts were at wrong places. With added noise, 127 of 532 were missed. The cuts that were found lay about 1 millisecond before the hit on average. In a blurred 100 BPM drum recording, only 10 hits were found. Use the beat grid for such recordings.

### At loudness changes

The level $L(t)$ is measured in decibels over 20 milliseconds. A new piece starts when $L(t)$ has moved by the **loudness step** away from the level at the beginning of the current piece. A sound that fades out is therefore cut again each time it has become quieter by one step.

### Into pieces of equal energy

The energy up to sample $n$ is $E(n) = \sum_{k \le n} x[k]^2$. With $K$ pieces, piece $i$ starts where

$$E(n) = \frac{i}{K} E(N), \quad i = 0, \dots, K - 1.$$

Every piece holds the same energy, so the loud attack of a drum is cut finely and its quiet tail coarsely. This suits single sounds, which have only one hit.

### At notes

The **pitch** is found with the YIN method (see the references). It compares the sound with a copy of itself, delayed by a lag $\tau$:

$$d(\tau) = \sum_{k} (x[k] - x[k + \tau])^2, \quad d'(\tau) = \frac{d(\tau)}{\frac{1}{\tau} \sum_{j=1}^{\tau} d(j)}.$$

If the sound repeats every $\tau$ samples, $d'(\tau)$ is near 0, and the pitch is the sample rate divided by $\tau$. The **clarity** is $1 - d'(\tau)$. A moment has a pitch if its clarity is at least 0.8. The recording is cut where the nearest note changes, and also at hits, so that repeated notes are separated.

**Where it fails.** Noise, drums, chords, and notes that ring into each other have no single period. A piece gets a pitch only if at least half of it is clear and the middle half of its clear pitches lies within 1.5 semitones. All other pieces are reported as "no clear pitch". They are still used, but never moved within a key. The search covers 30 to 2,000 Hz. In my tests with synthetic tones, all pitches from C1 (33 Hz) to G♯5 (831 Hz) were right. Above that, a tone whose lowest partial is very weak can be reported one or two octaves too low. Metal springs often fail, because their partials are not multiples of one frequency.

### On the beat grid, equal pieces, and grains

The beat grid uses the **source tempo** $T$, the tempo of the recording. A piece of $m$ sixteenth notes lasts $15 m / T$ seconds. The tempo comes from your own number, from the file name if it contains one (such as `100-bpm`), or from a measurement. A recording can also have a beat that drifts, or no tempo at all. You choose this with `--timing steady`, `loose` or `none`. Without your choice, a measured tempo is used only if the hits really fall on a regular grid. [Page 18](18-two-recordings.md#two-tempos) explains the three kinds of timing, the judgement and the settings that move cuts onto the grid or away from it. **Limitation:** a measured tempo can be wrong, most often by a factor of two. A recording without a tempo cannot be cut on the beat grid, so it is cut at hits, and a note says so.

**Equal pieces** divide the length by a number. **Grains** all have one length, usually 20 to 300 milliseconds, and may overlap. Their places are a mixture of even and random positions, set by **scatter**.

### Edges

A sound that starts suddenly makes a click. Each piece is therefore faded in during the 2 milliseconds *before* $a_i$ and faded out during its last 2 milliseconds. The attack itself is not touched, and nothing of the next hit is heard. In the original order, the fade out of one piece and the fade in of the next lie at the same place, and their volumes add up to one:

$$(1 - u) x + u x = x.$$

So pieces in their original order give back the recording exactly, as it is after the inaudible low energy was removed. The tests check this. Grains have longer fades, set by **softness**.

## The mathematics of ordering

### How similar two pieces are

Each piece is described by a vector $v_i$ of 27 numbers: its level in 24 frequency bands relative to its strongest band, its loudness, its length, and the share of its energy in the first third. The difference between two pieces is the distance $\lVert v_i - v_j \rVert$. A distance of 1 corresponds to about 10 decibels in every band.

To replace a piece, the others are sorted by distance. The one at rank $r = 0, 1, 2, \dots$ gets the weight

$$w_r = (1 - q)^r,$$

where $q$ is the **similarity** setting. With $q = 1$ only the most similar piece can be chosen, and with $q = 0$ every piece is equally likely.

### The orders

- **Close to the original.** Piece $i$ stays in its place. With probability **change**, it is exchanged for another. Change also works on top of all other orders. Raising it with the same seed only adds exchanges.
- **Shuffled.** Every piece plays once in random order, then all play again in another order.
- **By similarity.** From each piece, the next one is chosen among those not yet played, with the weights $w_r$. High similarity gives slow changes of colour, and low similarity gives jumps.
- **Euclidean pattern.** Each pattern spreads its events as [evenly as possible](04-euclidean-rhythms.md) over a cycle. With several patterns, the pieces are first divided into groups of similar pieces, and each pattern plays one group.
- **L-system pattern.** A [rewriting rule](08-l-systems.md) produces a text. `F` plays a piece, a full stop rests, and `+` and `-` go to the next or previous piece on a line. The line is the direction in which the vectors $v_i$ differ most (the first **principal component**), from dark to bright.
- **Tone graph.** A [random walk](07-tone-graphs.md) in which every piece has arrows to its most similar pieces, with weights $1, \frac{1}{2}, \frac{1}{3}, \dots$, and one arrow to the piece that followed it in the recording.
- **Markov chain.** Every piece occurs only once in the recording, so a [chain](06-markov-chains.md) of single pieces could only repeat the original. The pieces are therefore first divided into groups of similar pieces (with the **k-means** method). The chain learns how often a piece of group $g$ was followed by one of group $h$, walks through the groups, and picks a random piece from each. **Limitation:** it remembers one step only, so it does not learn longer phrases.

### Rhythm

The order says *which* piece plays, and the rhythm says *when*. There are three rhythms: the cut points of the recording, stretched to the tempo of the loop (without a source tempo, nothing is stretched, and each piece goes to the nearest sixteenth note); the natural length of each chosen piece, rounded to sixteenth notes; or even steps. If the recording does not start on its first beat, the rhythm of the recording starts with the piece that contains the first beat. Euclidean and L-system patterns have a rhythm of their own.

A **phrase** of a few bars can repeat, with a chance that single events change at each repeat. Repetition is what lets a listener hear a pattern in an unstructured sound. Other settings leave out events, vary their loudness, delay every second sixteenth note (**swing**) or pull events onto the grid.

## What can be done to each piece

Each of twelve effects has a **chance** and an **amount**. The chance is the probability that a piece gets the effect, and it is 0 for all effects by default. Every effect has its own random numbers, so changing one chance does not change the others. The effects are pitch, reverse, stretch, quick repeats, distortion, coarser sound, metallic ringing, filter, echo, reverb, left-right position, and loudness.

If a piece and its slot (the time until the next event) differ in length, you choose what happens: play the whole piece, stop it, stretch it, change its speed, or repeat it.

### Less crowded, softer or harsher

Three settings work on the whole loop and are off at first. `order.thin` leaves out a share of the hits, the weakest first. `treat.choke` stops a piece when the next one starts. `treat.harshness` makes the loop softer (down to −1) or harsher (up to 1). It keeps the loudness, but the highest peak of the finished loop is then set to −1 decibel as always. **Limitation:** loops with different harshness can therefore differ in loudness. In a test with synthetic drums, the difference was 1.4 decibels. If a loop has several patterns, a piece is only stopped by the next piece of its own pattern, and each pattern is made harsher separately, so that the patterns still add up to the loop. [Page 18](18-two-recordings.md#fewer-and-shorter-hits) gives the formulas.

### Moving notes within the key

By default, the original notes are kept. If you raise the chance of moving, a piece with a clear pitch $p$ goes to the nearest note of the scale, and then up or down by a random number of notes of the scale.

The key can be estimated. The time spent on each of the 12 notes is compared, by correlation, with profiles that Krumhansl and Kessler measured in listening tests. **Limitation:** this needs at least three different notes, and it knows only major and minor. For other cases, such as an alarm that holds one note, choose the key yourself.

## The mathematics of an exact loop

Here $T$ is the **project tempo**, the tempo of the result. It is the one that you type, or else the source tempo, or else 120 BPM. One sixteenth note is rounded once to a whole number of samples, $S = \mathrm{round}(15 f_s / T)$. A loop of $B$ bars has exactly $16 B S$ samples. The real tempo is $T' = 15 f_s / S$, which differs from $T$ by less than 0.05% at the usual tempos and sample rates. Type $T'$ into your music program. The program prints it as the **exact tempo**.

What runs past the end of the loop, such as the tail of a piece or an echo, is added at its start. For a sound $s$ with volume $g$ at position $p$ in a loop of $N$ samples,

$$y[(p + n) \bmod N] \leftarrow y[(p + n) \bmod N] + g s[n].$$

At the end, the loop is multiplied by one number, so that its highest peak is −1 decibel. No other change of loudness is made unless you ask for it.

## Does the source decide the result?

I made one loop with each preset from 11 very different recordings, and compared their average spectra in 40 bands. I did the same with the older [auto kit](17-auto-kit.md).

| Method | Mean difference between recordings | Loops closest to their own recording |
| --- | --- | --- |
| the recordings themselves | 9.7 dB | 11 of 11 |
| the five presets | 9.6 to 9.8 dB | 11 of 11 (`texture`: 10 of 11) |
| auto kit, breakbeat drums | 7.7 dB | 2 of 11 |
| auto kit, techno drums | 5.3 dB | 2 of 11 |

The new loops differ from each other as much as the recordings do. **Limitation:** this compares average tone colour only. It does not measure rhythm or musical quality.

## Example

```python
from ession import Audio
from ession.looplab import cut, make_slices, prepare, preset_settings, write_slices

source = Audio.read("audio/example_1.wav")  # replace with your own recording
material = prepare(source, "example_1.wav")
print("tempo:", material.tempo, material.tempo_origin)

settings = preset_settings("bass")
settings.variations = 2
settings.set("order.change", 0.2)
settings.set("chance.reverse", 0.1)

pieces = cut(material, settings.cut)
print(len(pieces), "pieces")
loops = make_slices(pieces, settings)
for loop in loops:
    print(len(loop.mix), "samples:", loop.description)
write_slices(loops, "audio/docs/15_loops", pieces, settings)
```

On the command line, `--set NAME=VALUE` changes any setting, and `--list-settings` prints all names:

```sh
uv run scripts/loop_lab.py my_break.wav --preset hits --set order.method=markov --exclude 3,7
```

## What the code does

- `cutting.py` cuts, `ordering.py` orders, `treatment.py` changes pieces, and `slicer.py` joins the three and holds the presets.
- The rhythm and the sounds are two separate inputs of the ordering step. On this page they come from the same recording. [Page 18](18-two-recordings.md) explains how two or more recordings act on each other.
- The same recording, settings and seed give the same loops. **Limitation:** another version of librosa or pedalboard (the effects library) can change details.
- **Limitation:** every bar has four beats, and the tempo of a loop is constant.
- **Limitation:** MP3 files have a short silence at both ends, so they do not repeat cleanly. Use WAV or FLAC.

## Structure

- **Start with small changes.** Set *what differs* to the amount of change (`--compare change`). The first variation is then the recording itself, and the last has every piece exchanged. Choose the point where it is new but still holds together.
- **Limit the material.** A palette of 4 to 8 pieces often sounds more like a composed pattern than 60 pieces do.
- **Repeat.** A phrase of one or two bars gives even random grains a clear form.

## References

- A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator for speech and music", *Journal of the Acoustical Society of America* 111 (2002), 1917–1930. The code follows its difference function and its normalization, but chooses the lag in a simpler way.
- C. L. Krumhansl and E. J. Kessler, "Tracing the dynamic changes in perceived tonal organization in a spatial representation of musical keys", *Psychological Review* 89 (1982), 334–368, for the key profiles.
- librosa manual, [`onset_strength`](https://librosa.org/doc/0.11.0/generated/librosa.onset.onset_strength.html).
- Spotify, [pedalboard manual](https://spotify.github.io/pedalboard/), for the effects and the stretching.

I checked the details of the two papers against the Crossref catalogue. I did not read them again for this page.
