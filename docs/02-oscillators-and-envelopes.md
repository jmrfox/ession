# 2. Oscillators and envelopes

Previous: [Audio basics](01-audio-basics.md) · [Index](README.md) · Next: [Notes, pitch and sequences](03-notes-pitch-and-sequences.md)

## The idea

An **oscillator** makes a wave that repeats the same shape many times per second. The number of repeats per second is the **frequency**, in hertz (Hz), and you hear it as pitch. The shape decides the **timbre**, which is the character of the sound: smooth, hollow or buzzing. An **envelope** is a curve that changes the volume during a note, for example to fade it in and out.

## Why a musician would use it

Simple waveforms are the raw material of classic synthesizers. A low sawtooth or square wave is a common starting point for a techno bass, because it has many overtones that distortion and filters can work on. A sine wave has no overtones, so it suits a deep bass under a busy drum loop.

![Two periods of each waveform, and the volume envelope of a short tone](figures/waveforms.png)

## The mathematics

### Phase and waveform

Let $f$ be the frequency in hertz, $f_s$ the sample rate and $n$ the sample number. The **phase** says how far through its cycle the wave is, as an angle:

$$\varphi[n] = \frac{2 \pi f n}{f_s}.$$

One full cycle is $2 \pi$. The oscillator computes $a \cdot w(\varphi[n])$, where $a$ is the amplitude and $w$ is one of the functions below. Write $u = \varphi / (2 \pi) \bmod 1$ for the position within the cycle, from 0 up to 1.

| Name | What the code computes | Value at the start of a note | RMS level |
| --- | --- | --- | --- |
| `"sine"` | $\sin \varphi$ | 0 | $1/\sqrt{2}$, about 0.71 |
| `"square"` | the sign of $\sin \varphi$: $+1$, $0$ or $-1$ | 0, then $+1$ | 1 |
| `"sawtooth"` or `"saw"` | $2u - 1$, which rises | $-1$ | $1/\sqrt{3}$, about 0.58 |
| `"triangle"` or `"tri"` | $2 \lvert 2u - 1 \rvert - 1$ | $+1$ | $1/\sqrt{3}$, about 0.58 |

Many textbooks start the triangle at zero. The triangle here starts at its highest point. That changes nothing in the sound of a single tone, but it matters if you add two tones and expect their waves to line up.

### Overtones

A repeating wave can be written as a sum of sine waves whose frequencies are whole-number multiples of $f$. These are called **harmonics** or **overtones**, and the sum is called a **Fourier series**. For the shapes in the code, with $k$ the number of the harmonic:

$$\mathrm{square}(\varphi) = \frac{4}{\pi} \sum_{k = 1, 3, 5, \dots} \frac{\sin(k \varphi)}{k},$$

$$\mathrm{sawtooth}(\varphi) = -\frac{2}{\pi} \sum_{k = 1, 2, 3, \dots} \frac{\sin(k \varphi)}{k},$$

$$\mathrm{triangle}(\varphi) = \frac{8}{\pi^2} \sum_{k = 1, 3, 5, \dots} \frac{\cos(k \varphi)}{k^2}.$$

The set of frequencies in a sound, with the strength of each, is called its **spectrum**. The sawtooth has every harmonic, so it sounds full and bright. The square has only the odd ones, so it sounds hollow. The triangle's harmonics fall as $1/k^2$, so it sounds much softer.

### Aliasing

The series above never end, but a digital signal can hold only frequencies below $f_s / 2$ (see [page 1](01-audio-basics.md#the-highest-frequency-that-can-be-stored)). The code computes the shapes directly and does not remove the harmonics above the limit. Each harmonic $k f$ above the limit appears instead at the frequency

$$f_{\mathrm{alias}} = \lvert k f - m f_s \rvert,$$

where $m$ is the whole number nearest to $k f / f_s$. These false frequencies are usually not multiples of $f$, so they sound out of tune with the note.

![Spectrum of the sawtooth at 3010 Hz: the seven true harmonics, and many false frequencies between them](figures/aliasing.png)

**Limitation:** square and sawtooth tones therefore contain false frequencies at every pitch. They are weak for bass notes, because only harmonics with a high number $k$, and so a low level, pass the limit. They become clear for high notes, as in the figure. The triangle suffers much less. Methods that avoid the problem exist (see Stilson and Smith below), but `ession` does not use them.

### The envelope

`Oscillator` multiplies the start of the tone by a straight line from 0 to 1 (the **attack**) and the end by a straight line from 1 to 0 (the **release**). Both last 5 milliseconds by default. Without them, the wave would jump suddenly from silence, and a sudden jump contains energy at all frequencies, which you hear as a click. With an attack of $A$ samples the multiplier is

$$e[n] = \frac{n}{A - 1}, \quad n = 0, \dots, A - 1.$$

The release is the same line reversed. **Limitation:** each fade is shortened to at most half of the note, and there are no decay or sustain stages, which many synthesizers offer. The release happens inside the note's duration, so it does not ring on into the next note.

## Your own waveform

`waveform` can be any function that takes an array of phases and returns an array of sample values. Keep the result between $-1$ and $+1$. This is the easiest way to get harsh tones, because you can shape the wave however you like.

```python
import numpy as np

from ession import Audio, Oscillator


def driven(phase):
    """Two sines, one bending the phase of the other, then distorted."""
    bent = np.sin(phase + 2.5 * np.sin(2 * phase))
    return np.tanh(4 * bent)


tones = []
for shape in ["sine", "triangle", "square", "sawtooth", driven]:
    osc = Oscillator(shape, attack=0.002, release=0.05)
    tones.append(osc.generate(frequency=55.0, duration=0.5, amplitude=0.8))

audio = Audio.concatenate(*tones)
print(audio)  # Audio(2.500s, 44100Hz, mono, 16-bit)
audio.write("audio/docs/02_waveforms.wav")
```

`tanh` (the hyperbolic tangent) is a smooth curve that passes small values almost unchanged and presses large values towards $-1$ or $+1$. Used this way it is a gentle form of clipping.

## Harsh but organized

The function `driven` repeats every $2 \pi$, so its output has only true harmonics of $f$, apart from aliasing. However strongly you distort it, it stays a pitched tone. That is the difference between a harsh tone and noise: the harsh tone has a dense spectrum, but the spectrum is ordered.

Aliasing is also usable. Play a sawtooth line two or three octaves higher than normal. The false frequencies move in the opposite direction to the melody whenever they are folded back once, which gives a metallic, broken sound that still follows your notes exactly.

## References

- T. Stilson and J. O. Smith, "Alias-Free Digital Synthesis of Classic Analog Waveforms", CCRMA, Stanford University. [PDF](https://ccrma.stanford.edu/~stilti/papers/blit.pdf).
- V. Välimäki and A. Huovilainen, "Antialiasing Oscillators in Subtractive Synthesis", *IEEE Signal Processing Magazine* 24(2), 2007, pp. 116–125. [doi:10.1109/MSP.2007.323276](https://doi.org/10.1109/MSP.2007.323276).
