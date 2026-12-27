# 14. Harsh but organized: combining the parts

Previous: [Working with recordings](13-working-with-recordings.md) · [Index](README.md) · Next: [The loop lab page](15-loop-lab-page.md)

## The idea

Harsh music and random noise are different things. A distorted break at 175 beats per minute can be extremely rough and still be highly organized, because its events come back in a pattern. This page makes that statement precise, and then uses it to build a piece in which disorder is a **process**: it grows, reaches a peak and is resolved.

## Two separate kinds of order

- **Order in the spectrum** is about which frequencies sound at one moment. A dense, rough spectrum is what we call harsh.
- **Order in time** is about how well you can predict what comes next: when the next hit falls, and which one it is.

You can choose the two separately. This table is a rough guide, not a law:

| | Predictable in time | Unpredictable in time |
| --- | --- | --- |
| **Smooth spectrum** | a sine-wave arpeggio (the notes of a chord played one after another) | soft random tones |
| **Rough spectrum** | distorted break, industrial techno | random noise bursts |

The lower left cell is the target for the styles this library is meant to serve. The generators on the earlier pages mostly control order in time. Distortion, dense grains and automaton waveforms control the spectrum.

## The mathematics

### Entropy

Let a step of the music have $S$ possible events with probabilities $p_1, \dots, p_S$. The **entropy** of the step, in bits, is

$$H = -\sum_{i=1}^{S} p_i \log_2 p_i.$$

It is 0 when the event is certain and $\log_2 S$ when all events are equally likely. For music in which each step depends on the previous one, use the [entropy rate](06-markov-chains.md#how-organized-is-a-chain) instead.

| Source of events | Entropy per step |
| --- | --- |
| Euclidean rhythm, L-system, cellular automaton with a fixed start | 0 bits |
| Markov chain from [page 6](06-markov-chains.md) (4 states) | 1.68 bits |
| Uniform choice among 16 slices | 4 bits |

**Limitation of this measure:** entropy describes the rule that makes the choices, not what a listener perceives. Rule 30 has entropy 0, because its rule is fixed, but it sounds random. A chosen pattern that is repeated also adds no entropy after its first appearance, although the choice itself was random. That last fact is useful: *choosing at random and then repeating* is a cheap way to get organized material.

### Distortion does not add disorder

Distortion that acts on each sample separately replaces a signal $x[n]$ by $h(x[n])$ for a fixed function $h$. Two consequences follow:

1. **Repetition survives.** If $x[n + N] = x[n]$ for all $n$, then $h(x[n + N]) = h(x[n])$. A loop stays a loop of the same length.
2. **Entropy cannot rise.** For any random quantity $X$ with separate possible values, $H(h(X)) \le H(X)$. A fixed function can make two different inputs equal, but it can never make one input give two different outputs.

At the same time, a curved $h$ adds new frequencies. For example, $\sin^2(\theta) = \frac{1}{2} - \frac{1}{2} \cos(2 \theta)$, so squaring a tone gives a tone at twice the frequency. The function $\tanh(g x)$, with a **drive** $g$ greater than 1, adds many odd multiples. If two frequencies $f_1$ and $f_2$ are present, new ones appear at sums and differences such as $2 f_1 - f_2$. This is why distorted chords sound much rougher than distorted single notes.

So distortion moves a sound down in the table above, from smooth to rough, without moving it to the right.

### A control for disorder

Take an ordered sequence, for example the slices of a break in their original order. At each step, with probability $\varepsilon$, play a slice chosen at random from all $S$ slices. Otherwise, play the correct one. The random choice can also hit the correct slice, so the probabilities are

$$p_{\text{correct}} = 1 - \varepsilon + \frac{\varepsilon}{S}, \quad p_{\text{each other}} = \frac{\varepsilon}{S}.$$

Put these into the formula for $H$, and the entropy rises smoothly from 0 at $\varepsilon = 0$ to $\log_2 S$ at $\varepsilon = 1$. Now let $\varepsilon$ change over the bars $b = 0, \dots, B - 1$, for example as

$$\varepsilon_b = \varepsilon_{\max} \sin^2\left(\frac{\pi b}{B - 1}\right).$$

The first and last bars are exactly the original. The disorder lies in between, as a journey with a beginning and an end.

![Slices replaced at random over 16 bars, and the entropy of each bar](figures/entropy_arc.png)

## A complete piece

This script makes 16 bars from one recording. It cuts one bar into 16 slices, disturbs their order along the arc above, adds distortion that follows the same arc, and lays a kick and a grain cloud around it.

```python
import numpy as np

from ession import Audio, EuclideanRhythm, GrainCloud, Oscillator, Sequence

TEMPO, BARS, STEPS = 140, 16, 16
rng = np.random.default_rng(5)

# 1. One bar of source material, cut into 16 slices.
#    Replace the file with your own break, and trim it to exactly one bar.
source = Audio.read("audio/example_1.wav")
SR = source.sample_rate
source = Audio(source.data.mean(axis=1), SR)  # mono keeps the example simple
bar = source.trim(0.0, 2.0)
size = len(bar) // STEPS
slices = [bar.data[i * size : (i + 1) * size, 0] for i in range(STEPS)]

# 2. The arc of disorder: from 0 up to 0.6 and back to 0.
eps = 0.6 * np.sin(np.pi * np.arange(BARS) / (BARS - 1)) ** 2

# 3. Place the slices on the grid of the new tempo.
step = 60 / TEMPO / 4 * SR
total = round(BARS * STEPS * step)
chopped = np.zeros(total)
fade = np.linspace(0, 1, int(0.002 * SR))
for b in range(BARS):
    for s in range(STEPS):
        which = rng.integers(STEPS) if rng.random() < eps[b] else s
        start = round((b * STEPS + s) * step)
        stop = round((b * STEPS + s + 1) * step)
        piece = slices[which][: stop - start].copy()
        piece[: len(fade)] *= fade
        piece[-len(fade) :] *= fade[::-1]
        chopped[start : start + len(piece)] = piece

# 4. Distortion that rises and falls with the same arc.
drive = np.interp(np.arange(total) / (STEPS * step), np.arange(BARS), 2 + 20 * eps)
chopped = np.tanh(drive * chopped)

# 5. A strict kick drum: the fixed point that the listener can hold on to.
kick_notes = EuclideanRhythm(4, 16).generate_notes(cycles=BARS, pitch="A1")
thump = Oscillator("sine", attack=0.001, release=0.09)
kick = Sequence(kick_notes, tempo=TEMPO, oscillator=thump).render(sample_rate=SR)
kick_line = np.tanh(3 * kick.data[:, 0])

# 6. A quiet cloud from a narrow part of the same source, pitched down.
cloud = GrainCloud(
    source, grain_length=(40, 90), pitch=-12, position=(0.2, 0.24),
    density=60, seed=2,
).render(total / SR)

# 7. Mix in stereo. The drums sit in the centre.
centre = Audio(np.column_stack([chopped, chopped]), SR)
kick_stereo = Audio(np.column_stack([kick_line, kick_line]), SR)
piece = Audio.mix(centre, kick_stereo, cloud, levels=[0.6, 0.8, 0.3])
piece.normalize(0.95).write("audio/docs/14_piece.wav")
print(piece)
```

Things to change first:

- **The source.** The supplied file is a plain synthetic melody. A real drum break makes far more difference than any setting. Change the `2.0` in `source.trim(0.0, 2.0)` to the length of one bar of your break in seconds. **Limitation:** the slices are cut to fit the new tempo but never stretched, so if your break is faster than `TEMPO`, there is a short silence after every slice.
- **The highest value of `eps`** (0.6). Around 0.2 it sounds like fills. Around 0.8 the break falls apart in the middle.
- **The seed.** Make ten versions with ten seeds, and keep the best.
- **The random choice itself.** `rng.integers(STEPS)` picks any slice. Choosing only among slices that hold a snare or a kick keeps more of the groove.

## A checklist

1. Start from something that already repeats: a loop, a riff or a Euclidean pattern.
2. Keep at least one layer strict, usually the kick.
3. Use randomness to choose between options that are all acceptable, or to move one setting slowly.
4. When a random choice sounds good, freeze it with a seed and repeat it.
5. Give the disorder a shape over time, and bring the order back.
6. Get the harshness from distortion, dense grains and rough waveforms.
7. Listen. None of these numbers can tell you whether it is good.

## References

- C. E. Shannon, "A Mathematical Theory of Communication", *Bell System Technical Journal* 27, 1948, pp. 379–423 and 623–656. [doi:10.1002/j.1538-7305.1948.tb01338.x](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x).
- T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd edition, Wiley, 2005. [doi:10.1002/047174882X](https://doi.org/10.1002/047174882X).
- C. Roads, "A Tutorial on Non-Linear Distortion or Waveshaping Synthesis", *Computer Music Journal* 3(2), 1979, p. 29. [doi:10.2307/3680281](https://doi.org/10.2307/3680281).
