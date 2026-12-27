# 9. Poisson events

Previous: [L-systems](08-l-systems.md) · [Index](README.md) · Next: [Random walks](10-random-walks.md)

## The idea

Think of raindrops on a roof. You know roughly how many fall each second, but no drop knows about the others. A **Poisson process** is the mathematical model of this: events at random times, with a fixed average **rate**, each independent of the rest. `PoissonProcess` makes the event times, a series of clicks at those times, or copies of a clip scattered at those times.

## Why a musician would use it

It gives a natural-sounding scatter for things that should not have a pulse, such as crackle, debris or distant hits. Xenakis used the Poisson distribution to plan how the sound events of his piece *Achorripsis* are spread out, and describes the method in his book listed below.

For rhythmic music, use it differently: let the process decide *which* grid steps are used, not the exact times. The figure shows both.

![Poisson event times, the same events moved to a sixteenth-note grid, and regular events; and the distribution of gaps](figures/poisson.png)

## The mathematics

Let $\lambda$ be the rate in events per second.

### The gaps

Divide a time $g$ into $m$ tiny pieces. The chance of an event in one piece is about $\lambda g / m$, independently of the others. The chance of no event in any piece is

$$\left(1 - \frac{\lambda g}{m}\right)^m \to e^{-\lambda g} \quad \text{as } m \to \infty.$$

So the gap $G$ until the next event satisfies $\Pr(G \gt g) = e^{-\lambda g}$. This is the **exponential distribution**. Its mean is $1/\lambda$, and its standard deviation (typical distance from the mean) is also $1/\lambda$. Short gaps are the most common, but long silences do occur. The process has no memory: a long silence does not make an event "due".

The code draws exponential gaps and adds them up:

$$t_j = G_1 + G_2 + \dots + G_j.$$

### The counts

The number of events $K$ in a time $d$ follows the **Poisson distribution**:

$$\Pr(K = k) = \frac{(\lambda d)^k}{k!} e^{-\lambda d}.$$

Its mean and its variance (the square of the standard deviation) are both $\lambda d$. With 8 events per second, a 4-second clip has 32 events on average, and typically between about 26 and 38, because $\sqrt{32}$ is about 6.

### Overlap and level

If each copy of a clip lasts $\ell$ seconds, then $\lambda \ell$ copies sound at once on average. The level grows as described for [grain clouds](05-grain-clouds.md#the-cloud).

### Events on a grid

If you move each event to the nearest step of a grid with spacing $\Delta$, the chance that a step gets at least one event is $1 - e^{-\lambda \Delta}$. (The first step of the grid gets events from only half a spacing.) So each step is an independent, unfair coin toss. To make a fraction $q$ of the steps sound, choose

$$\lambda = -\frac{\ln(1 - q)}{\Delta}.$$

### Why it does not groove

Among all random gaps with a given average, exponential gaps have the highest entropy. In this exact sense, Poisson timing is the *least* organized timing with a given rate. That is why it works well for a background, and why it needs a grid, or another layer with a pulse, to work as rhythm.

## What the code does

- `event_times(duration)` returns the times in seconds.
- `to_impulse_audio(duration)` sets single samples to `amplitude`, and all others to zero. Each is a click. **Limitation:** two events that fall on the same sample give one click, not a louder one.
- `scatter_sound(sound, duration, amplitude_range)` adds a copy of `sound` at each time, with a random volume in the range. Copies that run past the end are cut off without a fade. The result is not normalized, so call `normalize` before writing.
- **Limitation:** `scatter_sound` always returns a 16-bit clip, even if `sound` had 24 or 32 bits. Set `result.bit_depth = 24` before writing if you need it.
- **Limitation:** the rate cannot change over time. To get a changing density, make several clips with different rates and join them, or make a dense one and remove events.
- **Difference from the textbook:** the code draws at most $\lfloor 2 \lambda d \rfloor + 10$ gaps, so it could miss events in a clip that has far more events than expected. The chance of that is at most about 0.4 in a million, so you can ignore it.

## Example: free scatter against scatter on a grid

```python
import numpy as np

from ession import Audio, Oscillator, PoissonProcess

TEMPO = 140
step = 60 / TEMPO / 4
length = 4 * 16 * step  # four bars

hit = Oscillator("square", attack=0.001, release=0.04).generate(110, 0.05)

# Free scatter: a background without a pulse.
free = PoissonProcess(rate=6, seed=1).scatter_sound(hit, length)
free.normalize(0.9).write("audio/docs/09_free.wav")

# Scatter on the grid. On average, 40% of the steps sound; this seed
# happens to give 9 of 16. The choice is made for one bar.
rate = -np.log(1 - 0.4) / step
times = PoissonProcess(rate, seed=6).event_times(16 * step)
steps = np.unique(np.round(times / step).astype(int) % 16)
print("steps used:", steps)

# Repeat the same choice in every bar. The repetition makes it a rhythm.
out = np.zeros((round(length * 44100), 1))
for bar in range(4):
    for s in steps:
        start = round((bar * 16 + s) * step * 44100)
        piece = hit.data[: len(out) - start]
        out[start : start + len(piece)] += piece
Audio(out).normalize(0.9).write("audio/docs/09_grid.wav")
```

## Harsh but organized

- **Choose once, then repeat.** Random choice followed by exact repetition sounds composed. The second half of the example does this. Change the seed every 4 or 8 bars for a new pattern.
- **Keep the free version in the background.** Quiet, irregular crackle behind a strict kick makes the kick sound more regular by contrast.
- **Use bursts.** A few bars with a high rate before a section change work as a build-up, because the listener hears the density rise.

## References

- J. F. C. Kingman, *Poisson Processes*, Oxford University Press, 1992. [doi:10.1093/oso/9780198536932.001.0001](https://doi.org/10.1093/oso/9780198536932.001.0001).
- I. Xenakis, *Formalized Music: Thought and Mathematics in Composition*, revised edition, Pendragon Press, 1992.
- T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd edition, Wiley, 2005, for distributions with the highest entropy. [doi:10.1002/047174882X](https://doi.org/10.1002/047174882X).
