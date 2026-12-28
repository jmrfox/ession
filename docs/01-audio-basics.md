# 1. Audio basics

[Index](README.md) · Next: [Oscillators and envelopes](02-oscillators-and-envelopes.md)

## The idea

Sound is a change of air pressure over time. A computer stores it as a long list of numbers, where each number gives the height of the wave at one instant. Each number is called a **sample**. (Musicians also use the word "sample" for a short recording. In these pages, a short recording is called a **clip**, a **recording** or a **source**.)

In `ession`, the class `Audio` holds these numbers together with the **sample rate**, which is how many samples make up one second. Every generator in the library gives back an `Audio` object, or a list of numbers that you can use to change one.

## Why a musician would use it

`Audio` does the jobs that you would otherwise do by hand in an editor such as Audacity: open a file, cut a piece out, join pieces, layer pieces, set the level and save. Because each job is one line of code, you can repeat it a hundred times with small changes and keep only the results that you like.

## The mathematics

### Sampling

Let $f_s$ be the sample rate in samples per second (44,100 by default). Let $x(t)$ be the continuous wave at time $t$ in seconds. The stored samples are

$$x[n] = x(n / f_s), \quad n = 0, 1, \dots, N - 1,$$

where $n$ counts samples and $N$ is the number of samples. The duration is $N / f_s$ seconds. In the code, `len(audio)` is $N$ and `audio.duration` is $N / f_s$.

When you ask for a duration of $d$ seconds, almost every part of the library uses $N = \lfloor d f_s \rfloor$, where $\lfloor \cdot \rfloor$ means "round down to a whole number". The result can therefore be up to one sample (0.023 milliseconds) shorter than you asked for. This matters only when you join many short pieces yourself. `Sequence` avoids the problem, as [page 3](03-notes-pitch-and-sequences.md#timing-and-loop-length) explains. `Sequence` and `GrainCloud` are the exceptions to the formula: they round to the nearest sample.

### The highest frequency that can be stored

A sine wave with frequency $f$ hertz (cycles per second) has the samples $\sin(2 \pi f n / f_s)$. Adding $f_s$ to $f$ adds $2 \pi n$ to the angle, which is a whole number of turns, so the samples do not change:

$$\sin\left(2 \pi (f + f_s) \frac{n}{f_s}\right) = \sin\left(2 \pi f \frac{n}{f_s} + 2 \pi n\right) = \sin\left(2 \pi f \frac{n}{f_s}\right).$$

Two different frequencies can therefore give exactly the same samples. Only frequencies below $f_s / 2$ are free of this confusion. This limit is called the **Nyquist frequency**, and it is 22,050 Hz at the default rate. A component above the limit is not removed. It is heard at a wrong, lower frequency, which is called **aliasing**. [Page 2](02-oscillators-and-envelopes.md#aliasing) shows where this happens in the library.

### Level, normalizing and decibels

The range from $-1$ to $+1$ is called **full scale**. The **peak** of a clip is $P = \max_n \lvert x[n] \rvert$, the largest distance from zero. `normalize(peak=p)` multiplies every sample by the same number:

$$y[n] = \frac{p}{P} x[n].$$

The shape of the wave does not change. For stereo, one peak is found over both channels, so the balance between left and right is kept. A silent clip is returned unchanged. **Limitation:** a clip with no samples at all raises an error.

Levels are often given in **decibels** (dB), a logarithmic scale. A level $a$ is $20 \log_{10}(a)$ decibels relative to full scale, so 1.0 is 0 dB and 0.5 is about $-6$ dB.

Normalizing sets the peak, not the loudness that you hear. A better first estimate of loudness is the **root mean square** (RMS):

$$\mathrm{RMS} = \sqrt{\frac{1}{N} \sum_{n=0}^{N-1} x[n]^2}.$$

Two clips with the same peak can have very different RMS values. The library does not have an RMS function, but `np.sqrt(np.mean(audio.data**2))` computes it.

### Layering

`Audio.mix` adds clips together, with one multiplier (a **level**) $g_k$ for each clip $x_k$:

$$y[n] = \sum_{k=1}^{K} g_k x_k[n].$$

Shorter clips are treated as if silence followed them, so the result is as long as the longest clip. The sum can go beyond full scale. If $K$ clips have the same RMS value $R$ and are unrelated to each other, the products between different clips average out to about zero, so the RMS of the sum is about $R \sqrt{K}$. If the $K$ clips are identical, it is exactly $R K$. `mix` does not lower the level for you, so call `normalize` afterwards.

### Clipping and bit depth

![A wave with peak 1.6: flattened at full scale by a 16-bit file, and kept in shape by normalize](figures/clipping.png)

In memory, samples may be larger than 1. When a 16-bit or 24-bit file is written, every sample beyond full scale is set to full scale. This is called **hard clipping**, and it adds harsh overtones. The figure shows what was read back from a real 16-bit file. You can use clipping on purpose, but `normalize` before writing if you do not want it. A 32-bit file written by `ession` keeps values beyond full scale, because it stores decimal numbers.

The **bit depth** $b$ is how many binary digits store each sample. Rounding to $b$ digits adds a small error. If that error is spread evenly over one rounding step, the ratio between a full-scale sine wave and the error is about $6.02 b + 1.76$ dB, which is about 98 dB for 16 bits.

## What the code does

| Call | What it does |
| --- | --- |
| `Audio.read(path)` | Reads a sound file: WAV, FLAC, MP3, M4A, OGG, AIFF and some others. **Limitation:** only mono and stereo files are accepted. |
| `audio.write(path)` | Writes a file and creates the folder if needed. It replaces an existing file without asking. |
| `audio.trim(start, end)` | Returns a new clip between two times in seconds. A negative time counts from the end, because Python slicing works that way. It adds no fade, so a cut in the middle of a wave can click. |
| `Audio.concatenate(a, b, ...)` | Joins clips end to end, with no fade between them. |
| `Audio.mix(a, b, levels=[...])` | Layers clips. |
| `audio.normalize(peak)` | Changes the clip itself, and also returns it. The other operations leave the original unchanged. |
| `audio.plot()` | Draws the waveform. The vertical axis is fixed just beyond full scale, so louder parts are cut off in the picture. |

`concatenate` and `mix` raise an error if the clips have different sample rates or different numbers of channels. **Limitation:** the library has no function that changes the sample rate, so convert files to one rate before you combine them. Both functions give the result the bit depth of the first clip.

## Example

```python
import numpy as np

from ession import Audio

source = Audio.read("audio/example_1.wav")  # replace with your own file
print(source)

# Cut out half a second, repeat it, and add a quieter late copy as an echo.
piece = source.trim(0.0, 0.5)
loop = Audio.concatenate(*[piece] * 8)
gap = Audio.silence(0.125, sample_rate=source.sample_rate)
echo = Audio.concatenate(gap, loop).trim(0.0, loop.duration)
layered = Audio.mix(loop, echo, levels=[1.0, 0.5])

print("peak before:", round(float(np.max(np.abs(layered.data))), 2))
layered.normalize(0.9).write("audio/docs/01_layered.wav")
```

The echo clip has the same number of channels as the source only because this source is mono. For a stereo source, add `channels=2` to `Audio.silence`.

## Structure

Clipping is a simple example of a useful principle. It makes a sound rougher, but it treats equal inputs equally. If the input repeats every bar, the clipped output repeats every bar too. You add harshness without adding disorder. [Page 14](14-structure.md) develops this idea, and uses a smoother kind of clipping.

## References

- C. E. Shannon, "Communication in the Presence of Noise", *Proceedings of the IRE* 37(1), 1949, pp. 10–21. [doi:10.1109/JRPROC.1949.232969](https://doi.org/10.1109/JRPROC.1949.232969). This paper contains the sampling theorem.
- J. O. Smith III, *Spectral Audio Signal Processing*, W3K Publishing, 2011. [Free online edition](https://ccrma.stanford.edu/~jos/sasp/).
