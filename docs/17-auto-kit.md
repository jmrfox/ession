# 17. The auto kit (in development)

Previous: [The loop lab page](16-loop-lab-page.md) · [Index](README.md) · Next: [Two recordings](18-two-recordings.md)

## The idea

The **auto kit** is an older, separate part of the [loop lab](15-loop-lab.md). It is off by default and still in development. **Limitation:** it gives every loop fixed drum roles, filters and shortens the sounds to fit them, and synthesizes the techno kick. Drums from very different recordings can therefore sound alike. In a [comparison](15-loop-lab.md#does-the-source-decide-the-result), only 2 of 11 loops were closest to their own recording. Use the main loop lab if the recording should decide the result.

The auto kit turns one recording into finished loops. It listens to the recording, cuts out its drum-like moments, and plays them in patterns in two styles: breakbeat and hard industrial techno. Each result comes as three separate **layers** (low end, percussion and texture) and a rough mix of the three.

```sh
uv run scripts/loop_lab.py --auto-kit my_sample.wav
```

This page explains the mathematics. Add `--help` to see all settings. The main ones are `--density` (how many optional hits play), `--destruction` (how harsh the sound is), `--drift` (how much the loop changes from bar to bar) and `--style`. The command writes a mix and three layers for each variation, `loops.json` with every choice, and `index.html` for listening.

## Why a musician would use it

It gives you many usable starting points quickly. All layers have exactly the same length, so you can import them into Audacity at time zero, mute one, or combine the low end of one variation with the texture of another at the same tempo. Chance only selects between musical options, such as which pattern or which hit. It never makes the sound itself.

![Hits that join at each density, the volume curves of the techno style, and the drift curve](figures/auto_kit.png)

## The mathematics of listening

### Finding hits

A **hit** is a moment where the sound suddenly gets louder. The library librosa proposes such moments. The code then compares the level just before and just after each one. With $R_{\text{before}}$ and $R_{\text{after}}$ for the RMS level (see [page 1](01-audio-basics.md#level-normalizing-and-decibels)) of the 40 milliseconds on each side, the contrast in decibels is

$$C = 20 \log_{10} \frac{R_{\text{after}}}{R_{\text{before}}}.$$

A hit counts if $C \ge 8$ dB, which means that the level rises at least 2.5 times. (The code adds a tiny number to both levels, so that silence before a hit does not cause a division by zero. It also ignores hits that are almost silent themselves.) A hit lasts until the next proposed moment, but at most 0.6 seconds. Hits are ranked by their peak multiplied by $C$.

A recording with fewer than four such hits is treated as a **texture**, such as a drone. Its percussion is then cut from its loudest moments, and no tempo is guessed.

### Sorting hits into bands

From the spectrum of the first 0.1 seconds of a hit, the code computes $e_{\text{low}}$, the share of the energy below 150 Hz, and $e_{\text{high}}$, the share above 4,000 Hz. The hit is

- *low* if $e_{\text{low}} \ge 0.35$ and $e_{\text{low}} \ge e_{\text{high}}$;
- otherwise *high* if $e_{\text{high}} \ge 0.35$;
- otherwise *middle*.

**Limitation:** these limits are rough. A kick with a loud click can land in the middle band. If the middle or high band is empty, its instruments borrow hits from the other bands, with a filter that removes the lower frequencies. If the low band is empty, the kick is synthesized.

### Guessing the tempo

Let $o_j$ be the **onset strength**: how much the spectrum grows at frame $j$, with one frame every 512 samples. For a possible tempo $T$, the code lays a grid of eighth notes over the recording and measures how much onset strength falls on it:

$$G(T) = \frac{\max_{\varphi} \mathrm{mean}_{k} \ \tilde{o}(\varphi + k h)}{\mathrm{mean}_{j} \ o_j}, \quad h = \frac{60}{2 T} \cdot \frac{f_s}{512}.$$

Here $h$ is the length of an eighth note in frames, $\varphi$ is the starting point of the grid, and $\tilde{o}$ is the largest of a frame and its two neighbours, which allows a small timing error. A value near 1 means that the grid explains nothing.

The candidates are librosa's own estimate, that estimate multiplied by 2, 1/2, 2/3, 3/2, 3/4 and 4/3, and, for recordings shorter than 30 seconds, the tempos at which 4, 8, 12, 16, 24, 32, 48 or 64 beats fill the recording exactly. The last group gets a bonus of 10%, because many short recordings are loops. The best candidate between 60 and 200 beats per minute wins.

**Limitation:** a tempo and its double fit the same recording almost equally well, so the guess can be wrong by a factor of two. Each style therefore doubles or halves the guess until it falls into its own range, 120 to 180 for breakbeat and 130 to 160 for techno. **Limitation:** these ranges are narrower than a factor of two, so some tempos cannot reach them. For example, 60 becomes 120, which is outside the techno range, so techno uses the nearest end, 130. The texture is then stretched to that tempo. Use `--tempo` to choose the tempo yourself.

## The mathematics of an exact loop

### One rounding

One bar has 16 steps (sixteenth notes). At tempo $T$, the length of a step is rounded once to a whole number of samples:

$$S = \mathrm{round}\left(\frac{15 f_s}{T}\right).$$

Everything else is a whole number of steps, so a loop of $B$ bars has exactly $16 B S$ samples, and no errors add up. The price is that the real tempo is

$$T' = \frac{15 f_s}{S}, \quad \left\lvert \frac{T'}{T} - 1 \right\rvert \le \frac{1}{2 S}.$$

At 44,100 samples per second, 145 beats per minute gives $S = 4562$ and $T' = 145.0022$. Type $T'$, which the command prints, into your music program. This differs from [`Sequence`](03-notes-pitch-and-sequences.md#timing-and-loop-length), which keeps the tempo and lets single notes differ by one sample.

### Sound that runs past the end

In a loop, the end is followed by the start. A hit with samples $s[n]$ that is placed at position $p$ with volume $g$ is therefore added on a circle of $N$ samples:

$$y[(p + n) \bmod N] \leftarrow y[(p + n) \bmod N] + g s[n].$$

Effects such as reverb and echo also have tails. The code runs each effect over the loop several times in a row, for at least 6 seconds before the last pass, and keeps only the last pass. By then the effect contains the tails of the earlier passes, as it would in an endless loop. **Limitation:** a tail that is still audible after this time is not complete. Also, the reverb behaves very slightly differently in each bar. In a test, the bars of the techno low layer differed by at most 0.0002 of full scale.

The texture is cut from a recording that was not a loop, so its end does not fit its start. The code hides the join with a **crossfade** of 30 milliseconds. With $\theta$ running from 0 to $\pi / 2$ during the fade,

$$y[n] = x[n] \sin \theta + x[N + n] \cos \theta.$$

The start fades in while the sound that would have followed the end fades out. Because $\sin^2 \theta + \cos^2 \theta = 1$, the average power stays level if the two sounds are unrelated.

## The mathematics of the patterns

### Density

Each style has a set of written patterns (6 for breakbeat, 4 for techno). Some hits always play, and the others are optional. Every optional hit gets one random number $u$ between 0 and 1, and plays if $u$ is less than `density`. So `density` is the chance that an optional hit plays. The numbers $u$ stay the same when you change the density, so with the same seed and without drift, raising it only adds hits. The left side of the figure shows this. **Limitation:** with drift (see below), the changes to single bars can turn out differently at another density, so some hits can also disappear.

An extra percussion part plays a [Euclidean rhythm](04-euclidean-rhythms.md) of 3, 5 or 7 hits in 16 steps, all of them optional. Breakbeat also has **swing**: every second sixteenth note is late by 0%, 10% or 20% of a step.

### Drift

With `drift` $D$, bar $b$ (counting from 0) of a loop with $B$ bars gets the amount

$$D_b = D \sin^2\left(\frac{\pi b}{B}\right).$$

The first bar is unchanged and the middle bar changes most. With probability $D_b$ a bar gets one change: a fill, a missing kick, a quick triple hit, other sounds, or more hits. If it does, a second one is drawn with probability $D_b^2$. The second draw has no effect if it picks the same one of the five changes again, which happens one time in five. The destruction $d$ (next section) rises along the same curve, to

$$d_b = d + 0.6 D_b (1 - d).$$

**Limitation:** the last bar is not completely calm. With 8 bars it has $D_b = 0.15 D$. The complete piece on [page 14](14-structure.md#a-control-for-disorder) divides by $B - 1$, so its last bar is exactly the original.

## The mathematics of the sounds

### The kick drum

The techno kick is synthesized. It is a sine wave whose frequency falls quickly to a root $f_0$, while its volume fades:

$$f(t) = f_0 \left(1 + (\kappa - 1) e^{-t / 0.03}\right), \quad y(t) = \sin\left(2 \pi \int_0^t f(\tau) d\tau\right) e^{-t / 0.2}.$$

Times are in seconds. With $\kappa = 6$, the kick starts at six times the root. The code replaces the integral by a running sum over samples. It then distorts the kick, fades it again, and adds the first 25 milliseconds of a low hit from your recording, if there is one.

The root is the strongest frequency of the recording between 40 and 120 Hz, moved by octaves to lie between 42 and 84 Hz, so the kick is in tune with the source. Breakbeat uses a low hit from the recording as its kick, with a quiet sine kick ($\kappa = 2$) underneath. If there is no low hit, it uses a synthesized kick with $\kappa = 5$.

### Ducking and the rumble

In techno, other sounds make room for the kick. If the last kick was $t$ beats ago, the volume is

$$q(t) = \min\left(1, \frac{t}{0.75}\right)^2,$$

so it is zero at the kick and full after three quarters of a beat. (In the last 5 milliseconds before a kick it falls to zero in a straight line, to avoid a click.) This imitates **sidechain compression**, in which one sound controls the volume of another. The rumble is the reverb of the kick, distorted and filtered below about 180 Hz, multiplied by $q$ and by one of four rhythms. The techno texture is first switched on in a rhythm of 5, 7, 9 or 11 of the 16 steps, spread evenly like a [Euclidean rhythm](04-euclidean-rhythms.md). Each time, it starts at full volume and fades over two steps, and an echo three steps later fills part of the gaps. The result is multiplied by $0.3 + 0.7 q$, so the kick lowers the texture to 30% but does not silence it.

### Destruction

Each layer uses its own amount $a$, which is $d_b$ multiplied by a scale: 1 for the percussion and the techno texture, 0.6 for the breakbeat texture and 0.35 for the low layer. Four effects follow each other:

1. **Resonance.** A short echo is fed back into itself. With delay $1/f_r$ and feedback $0.85 a$, it strengthens the frequency $f_r$ and its multiples. Here $f_r$ is 4 times the kick's root, or 8 times for the texture. The echo makes up $0.35 a$ of the result.
2. **Distortion.** Each sample becomes $\tanh(10^{30 a / 20} x)$. At $a = 1$ the sound is pushed 30 dB, or about 32 times, into the curve.
3. **Fewer bits.** Samples are rounded to steps of $2^{-(16 - 11 a)}$. At $a = 1$ that is steps of 1/32.
4. **Lower sample rate.** Each value is held until the next one, at a rate of $f_s 2^{-4 a}$, but at least 2,000 per second. Frequencies above half that rate come back at wrong places, as described on [page 1](01-audio-basics.md#the-highest-frequency-that-can-be-stored).

The low layer skips the last two effects. If the scaled amount is at most 0.01 in every bar, all four are skipped.

Strong distortion makes quiet moments as loud as loud ones, which would erase the rhythm. So the code partly restores the original rise and fall. Let $E_{\text{clean}}$ and $E_{\text{harsh}}$ be the levels over time before and after the effects, each measured over 10 milliseconds and divided by its own maximum. The result is multiplied by

$$\min\left(1, \frac{E_{\text{clean}}}{E_{\text{harsh}}}\right)^{0.6 a}.$$

### Levels

Each layer is scaled to a fixed RMS level, in decibels relative to full scale:

| | Low | Percussion | Texture |
| --- | --- | --- | --- |
| Breakbeat | −15 | −16 | −20 |
| Techno | −13 | −19 | −22 |

If the recording is a texture without hits, the texture layer gets 3 dB more. The mix is the plain sum of the layers. All four are then multiplied by one common number, so that the highest peak among them is −1 dB (0.891). The balance stays, and the layers at full volume still add up to the mix.

### A warning for noise

**Spectral flatness** compares the geometric mean and the ordinary mean of the power $P_k$ at $K$ frequencies:

$$F = \frac{\exp\left(\frac{1}{K} \sum_k \ln P_k\right)}{\frac{1}{K} \sum_k P_k}.$$

It is near 0 for a tone, because a few frequencies hold all the power. It is 1 if all $P_k$ are equal. For real white noise, the measured powers vary at random, and the result is about 0.56. The code averages $F$ over time, with more weight on loud moments, and warns if the percussion and texture together exceed 0.25. **Limitation:** the effects above lower the flatness of noise, so from a destruction of about 0.3 upwards the warning can miss it.

## What the code does

- `analyze(audio)` returns the hits, the tempo and the root frequency.
- `make_loops(analysis, settings)` returns a list of variations. Each has `layers` and `mix` as arrays, and a `description` of the choices in words.
- `write_loops(...)` writes the sound files, a summary (`loops.json`) and a page for listening (`index.html`).
- The variations of a style go through its patterns in a shuffled order, and take their textures from up to four of the loudest places in the recording. **Limitation:** a short recording has fewer different places. The same place is then used again, starting at another bar or beat.
- The same seed, settings and recording give the same loops. **Limitation:** a different version of librosa or of the effects library, pedalboard, can change the sound.
- **Limitation:** the texture is fitted to the tempo with a **phase vocoder**, a method that changes the length of a sound but not its pitch. It smears sharp attacks.
- **Limitation:** there are only two styles, every bar has four beats, and the tempo is constant.
- **Limitation:** MP3 files have a short silence at both ends, so they do not repeat without a gap. Use WAV or FLAC.
- **Limitation:** the code measures numbers, not quality. It cannot tell you which variation is good.

## Example

This makes one loop per style from Python. The kick and all layers stay at 140 beats per minute, where a step is exactly 4,725 samples.

```python
from ession import Audio
from ession.looplab import (
    LoopSettings, analyze, exact_tempo, make_loops, write_loops,
)

source = Audio.read("audio/example_1.wav")  # replace with your own recording
analysis = analyze(source)
print(analysis.summary())

settings = LoopSettings(variations=1, tempo=140, density=0.6, destruction=0.4, seed=2)
loops = make_loops(analysis, settings)
for loop in loops:
    print(loop.style, len(loop.mix), "samples;", 4 * 16 * 4725, "expected")
    print("  exact tempo:", exact_tempo(loop.tempo, loop.sample_rate))
    print("  ", loop.description)

write_loops(loops, "audio/docs/17_loops", analysis, settings, source_name="example_1.wav")
```

The supplied file is a plain synthetic melody without low or high hits, so most of the drums are filtered notes. A recording of drums, machines or metal gives much better material.

## Structure

- **Raise the destruction, keep the density low.** Few hits with much distortion sound heavy. Many hits with much distortion run together.
- **Layer across variations.** Use the low layer of one variation with the texture of another. They share a tempo, a root and a source, so they fit.
- **Use drift for a section change.** Repeat a loop without drift for 16 bars, and then play the version with drift once. The disorder grows and is resolved.
- **Choose by ear and note the seed.** The seed and settings are stored in `loops.json`, so a good result can be made again.

## References

The patterns are written by hand, loosely after classic breaks. The formulas on this page describe the code in [`ession/looplab`](../ession/looplab), and I compared the distortion, echo, bit reduction, kick range and loop lengths with its real output. For the tools that it uses:

- librosa manual, [`onset_detect`](https://librosa.org/doc/0.11.0/generated/librosa.onset.onset_detect.html), [`time_stretch`](https://librosa.org/doc/0.11.0/generated/librosa.effects.time_stretch.html) and [`spectral_flatness`](https://librosa.org/doc/0.11.0/generated/librosa.feature.spectral_flatness.html).
- Spotify, [pedalboard manual](https://spotify.github.io/pedalboard/), for the reverb, delay, distortion and filters.
