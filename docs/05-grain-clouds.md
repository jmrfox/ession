# 5. Grain clouds

Previous: [Euclidean rhythms](04-euclidean-rhythms.md) · [Index](README.md) · Next: [Markov chains](06-markov-chains.md)

## The idea

Cut a recording into very short pieces, called **grains**, each lasting from about 1 to 100 milliseconds. Fade each grain in and out, change its pitch if you like, and scatter many of them over time and between the left and right speakers. One grain is little more than a click. Hundreds of them per second blend into a new, continuous texture, called a **grain cloud**. The method is called **granular synthesis**.

## Why a musician would use it

Granular synthesis separates things that are normally tied together. You can stay on one moment of a recording for a minute, or turn a drum hit into a drone (a long held tone). The result keeps the character of the source, because every grain is a real piece of it. This makes it a good tool for building background layers from the same material as your loop.

![Left: the grain window for three fade settings. Right: a wide and a narrow choice of source positions](figures/grain_cloud.png)

## The mathematics

### One grain

Let $s[m]$ be the samples of the source, in mono. A grain has a length of $n_g$ samples, a pitch change of $p$ semitones, an amplitude $a$ and a starting point $b$ in the source. Its samples are

$$g[n] = a \cdot w[n] \cdot s(b + n r), \quad r = 2^{p/12}, \quad n = 0, \dots, n_g - 1.$$

- $r$ is the **playback speed**. Reading the source $r$ times faster multiplies every frequency by $r$, as on a tape machine. The grain keeps its length $n_g$ in the output, so it covers $(n_g - 1) r$ samples of the source. A higher pitch therefore needs a longer piece of source.
- $b + n r$ is usually not a whole number. Write it as $i + \eta$, with $i$ whole and $0 \le \eta \lt 1$. The code uses **linear interpolation**, which is a straight line between two neighbouring samples: $s(i + \eta) = (1 - \eta) s[i] + \eta s[i + 1]$. **Limitation:** linear interpolation slightly dulls the highest frequencies.
- **Limitation:** when a grain is pitched up, frequencies in the source above $f_s / (2 r)$ would pass the limit $f_s / 2$ and are heard at false, lower frequencies ([aliasing](02-oscillators-and-envelopes.md#aliasing)). The code does not filter them out. For example, a 15,000 Hz tone raised by one octave comes out at 14,100 Hz instead of 30,000 Hz. Bright sources pitched far up become gritty for this reason.
- $w[n]$ is the **window**, which is the fade. It is the Tukey window. Let $\alpha$ be the `fade` setting and $u = n / (n_g - 1)$ the position in the grain from 0 to 1. For $u \lt \alpha/2$ the window is

$$w = \frac{1}{2} \left(1 - \cos \frac{2 \pi u}{\alpha}\right).$$

The end of the grain mirrors the start, and the middle is 1. With `fade=1.0` the two halves meet and form a smooth bell, called a Hann window. With `fade=0` there is no window, and every grain clicks.

### The cloud

The density $D$ is the average number of grains per second. With `timing="random"`, the gaps between grain starts are random numbers with an exponential distribution and mean $1/D$. This is the Poisson process of [page 9](09-poisson-events.md). With `timing="regular"`, grain $j$ starts at exactly $j / D$ seconds. In both cases the first grain starts at time 0, which differs from a textbook Poisson process, where the first event also comes after a random gap.

If a grain lasts $\ell$ seconds, the average number of grains that sound at the same moment is

$$O = D \ell.$$

This **overlap** is the most useful number for predicting the result. Below about 1 you hear separate grains with silence between them. Well above 1 you hear a continuous texture. The defaults (50 grains per second, 50 milliseconds) give 2.5.

If the grains are unrelated to each other, their powers add. The mean square of the sum then grows in proportion to $D$, so the level grows as $\sqrt{D}$: four times the density makes the raw cloud about twice as strong (6 dB). This assumes that the grains are not copies of the same moment. `render` hides the change, because it scales the loudest sample to 0.9 unless you pass `normalize=None`.

### Regular timing can make a pitch

Suppose that timing is regular and every grain is identical (fixed position, pitch, length and amplitude, and placed in the same spot). The output then repeats exactly every $1/D$ seconds. A signal that repeats $D$ times per second contains only the frequencies $D, 2D, 3D, \dots$ The source and the window decide how strong each of these harmonics is, and the length of the grain decides how many of them are strong.

A short grain spreads the energy of the source over a wide range of frequencies, so many harmonics are strong. Above roughly 20 grains per second you then hear a tone with pitch $D$, whatever the pitch of the source was. **Limitation:** this works only if the grains are short, at most about $1/D$ seconds. A long grain keeps its energy close to the frequencies of the source, so only the multiples of $D$ nearest to them are strong, and you mostly hear the source.

I measured this with a 300 Hz source and $D = 80$, for which $1/D$ is 12.5 milliseconds. With 5-millisecond grains, the lines at 80, 160, 240, 320 and 400 Hz were all within about 7 dB of each other. With the default 50-millisecond grains, only the line at 320 Hz was strong, and the line at 80 Hz was about 100 dB weaker. In both cases, the level at 300 Hz was about 40 dB below the strongest line.

So `density=note_to_freq("E2")` with regular timing, `grain_length=5` and fixed values for the other settings plays a low E made from your recording. Here $1/D$ is not rounded, but each grain start is rounded to the nearest sample. This adds a small roughness, and it is the reason why the level at 300 Hz in the test was not zero.

### Placement between the speakers

Let the pan setting be $q$, from $-1$ (left) to $+1$ (right), and let $\theta = (q + 1) \pi / 4$. The left and right channels get the grain multiplied by $\cos \theta$ and $\sin \theta$. Because $\cos^2 \theta + \sin^2 \theta = 1$, the total power does not depend on the position. This is called **constant-power panning**. A grain in the centre is 0.71 in each channel.

## What the code does

Each of `grain_length` (milliseconds), `pitch` (semitones), `position` (0 to 1), `pan` and `amplitude` is either one number or a range `(low, high)`. For a range, each grain draws its own value, with every value equally likely. `density` and `fade` are always single numbers.

- `schedule(duration)` makes the list of grains without any sound. `render_grains(grains, duration)` turns a list into sound. `render(duration)` does both. You can change the list in between, which is the best way to bring order into a cloud.
- The `seed` is a number that fixes all the random choices. The same `seed`, settings and source always give the same cloud. Each call to `schedule` starts again from the seed. Changing one setting from a number to a range does not disturb the random choices of the others.
- **Limitation:** a stereo source is first averaged to mono.
- **Limitation:** `position` is where the grain starts. If the grain would run past the end of the source, it starts earlier instead. With a short source, many grains can end up at the same place.
- **Limitation:** the source must be long enough for the longest grain at the highest pitch in the ranges, or you get an error.
- **Limitation:** settings do not change over time within one cloud. To make a cloud develop, edit the schedule, as in the example.
- **Limitation:** grains that are still sounding at the end are cut off without a fade. A rendered cloud therefore does not loop cleanly by itself. The example shows how to fix that.

`scripts/grain_cloud.py` offers the same settings on the command line.

## Example: a cloud that loops and follows the beat

The cloud below slides slowly through the source, snaps its grains to a sixteenth-note grid, and folds its tail back to the start so that it loops without a click.

```python
from dataclasses import replace

import numpy as np

from ession import Audio, GrainCloud

source = Audio.read("audio/example_1.wav")  # replace with your own recording
TEMPO, BARS = 140, 2
step = 60 / TEMPO / 4  # one sixteenth note, in seconds
length = BARS * 16 * step

cloud = GrainCloud(
    source, grain_length=(30, 90), pitch=0, position=(0.0, 0.05),
    density=70, pan=(-0.7, 0.7), fade=0.6, seed=3,
)

grains = []
for i, grain in enumerate(cloud.schedule(length)):
    progress = grain.onset / length
    # Every second grain moves to the nearest sixteenth note.
    snapped = round(grain.onset / step) * step % length
    onset = snapped if i % 2 == 0 else grain.onset
    # The reading point moves through the first half of the source.
    position = grain.position + 0.5 * progress
    # Pitch is a choice between musical intervals, not any value.
    pitch = [0, 0, 0, -12, 7][i % 5]
    grains.append(replace(grain, onset=onset, position=position, pitch=pitch))

# Render with extra room for the tail, then add the tail to the start.
tail = 0.1
audio = cloud.render_grains(grains, length + tail, normalize=None)
n = round(length * audio.sample_rate)
looped = audio.data[:n].copy()
looped[: len(audio) - n] += audio.data[n:]

Audio(looped, audio.sample_rate).normalize(0.9).write("audio/docs/05_cloud_loop.wav")
print(len(grains), "grains,", n, "samples")
```

The tail (0.1 seconds) must be at least as long as the longest grain (0.09 seconds).

## Harsh but organized

A cloud with every setting at a wide range is close to noise, and different sources start to sound alike. To keep it organized, let only one or two settings vary, and choose their values from a musical set.

- **A narrow position range** keeps the cloud recognisable. The right side of the figure compares a narrow and a wide range.
- **Pitches from a short list**, such as octaves and fifths (0, 12, 7, $-12$), sound like a chord. A continuous range such as `(-5, 5)` sounds like a smear.
- **Regular timing at a musical rate.** Use $D$ equal to a note's frequency, with grains no longer than about $1/D$ seconds, for a grinding tone, or $D = 4 T / 60$ (one grain per sixteenth note at tempo $T$) for a rhythm.
- **For industrial grit**, use short grains (3 to 10 milliseconds), a low `fade` such as 0.1, and regular timing. The roughness then comes from the grain edges at a steady rate, so it has a pitch.

## References

- D. Gabor, "Acoustical Quanta and the Theory of Hearing", *Nature* 159, 1947, pp. 591–594. [doi:10.1038/159591a0](https://doi.org/10.1038/159591a0). This is an early source for the idea of describing sound as short elements.
- C. Roads, *Microsound*, MIT Press, 2001. [doi:10.7551/mitpress/4601.001.0001](https://doi.org/10.7551/mitpress/4601.001.0001).
- B. Truax, "Real-Time Granular Synthesis with a Digital Signal Processor", *Computer Music Journal* 12(2), 1988, p. 14. [doi:10.2307/3679938](https://doi.org/10.2307/3679938). His [web page on granular synthesis](https://www.sfu.ca/~truax/gran.html) gives typical grains as 10 to 30 milliseconds long, and densities from several hundred to several thousand grains per second, which is far denser than the defaults here.
- J. O. Smith III, ["Linear Interpolation"](https://ccrma.stanford.edu/~jos/pasp/Linear_Interpolation.html), in *Physical Audio Signal Processing*.
- SciPy manual, [`scipy.signal.windows.tukey`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.windows.tukey.html), the window function that the code calls.
