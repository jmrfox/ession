# 12. Chaos: the logistic map and the Lorenz system

Previous: [Cellular automata](11-cellular-automata.md) · [Index](README.md) · Next: [Working with recordings](13-working-with-recordings.md)

## The idea

A **chaotic system** follows an exact rule with no randomness, and yet its long-term behaviour cannot be predicted in practice. The reason is that tiny differences in the start grow quickly. Chaos is not the same as noise. A chaotic path keeps returning close to where it was before, but never repeats exactly.

`ession` has two famous examples. The **logistic map** is a one-line rule that jumps from value to value. The **Lorenz system** is a smooth motion in three dimensions that circles around two centres and switches between them at irregular moments.

## Why a musician would use it

A chaotic system gives variation with a recognisable character. It also has a control that leads from strict repetition to disorder, which is useful for a piece that should fall apart and come back together. Pressing (1988) and Bidlack (1992) describe composing with such systems.

---

## The logistic map

### The mathematics

The rule is

$$x_{n+1} = r x_n (1 - x_n),$$

with a **growth rate** $r$ and a starting value $x_0$ between 0 and 1. For $0 \le r \le 4$ all values stay between 0 and 1.

![Long-run values of the logistic map for each growth rate, and its Lyapunov exponent](figures/logistic.png)

**Where it settles.** A value that does not change satisfies $x = r x (1 - x)$, so $x^* = 1 - 1/r$. Close to that point, one step multiplies the distance from it by the slope of the rule, $r (1 - 2 x^*) = 2 - r$. The distance shrinks when $\lvert 2 - r \rvert \lt 1$, which means $1 \lt r \lt 3$.

**Period doubling.** Above $r = 3$, the map alternates between two values, then four, then eight, and so on. These doublings come faster and faster, and they end near $r = 3.5699$. Beyond that there is chaos, interrupted by windows of order. The widest window starts at $r = 1 + 2 \sqrt{2}$, about 3.828, where the map repeats every 3 steps.

**How chaotic?** The **Lyapunov exponent** is the average growth of small differences per step. In bits:

$$\Lambda = \lim_{N \to \infty} \frac{1}{N} \sum_{n=0}^{N-1} \log_2 \lvert r (1 - 2 x_n) \rvert.$$

A negative $\Lambda$ means that differences die out (order). A positive $\Lambda$ means chaos, and says how many bits of new detail each step reveals. At $r = 4$ it is exactly 1 bit per step, the same as a coin toss. I measured 0.71 bits at $r = 3.9$, the default.

### Listening to it

`to_audio(n_samples)` plays each value as one sample, rescaled to $2 x_n - 1$. A pattern that repeats every $p$ steps then has the frequency $f_s / p$. At 44,100 samples per second:

| $r$ | Period $p$ | What you hear |
| --- | --- | --- |
| below 3 | 1 | silence with an offset |
| 3.2 | 2 | 22,050 Hz, inaudible |
| 3.5 | 4 | 11,025 Hz, a very high whistle |
| 3.83 | 3 | 14,700 Hz, higher still |
| 3.9 | none | noise |

**Limitation:** so as direct sound, the map gives either extremely high tones or noise. To move the tones into a musical range, pass a lower `sample_rate`. For example, 1,760 samples per second puts the period-4 tone at 440 Hz. Such a file must be converted to 44,100 samples per second before you can mix it with others.

The map is more useful as a **control signal**, with one value per beat or per step. `to_control(n)` returns the plain values. Then a period of 4 is a pattern of four steps, and changing $r$ takes you from a loop into chaos and back.

### What to watch for

- The code accepts only $1 \lt r \le 4$ and $0 \lt x_0 \lt 1$. Above 4, the values would run away to minus infinity. At 1 or below, they die away to 0.
- **Limitation:** the default start `x0=0.5` gives an error at `r=4`, because the values would be 0.5, 1, 0, 0, 0, and so on. Use another start, such as 0.4.
- **Difference from the exact map:** at `r=4`, rounding in the computer can turn a value just below 1 into exactly 1, and everything after it would be 0. The code keeps values one rounding step below 1, so that the sequence climbs away from 0 again.
- The first values are a transition from the start to the long-run behaviour. Drop the first hundred or so if you want the settled pattern.

---

## The Lorenz system

### The mathematics

Lorenz found this system in 1963 while studying a simplified model of moving air. The state is a point $(x, y, z)$, and its speed is

$$\frac{dx}{dt} = \sigma (y - x), \quad \frac{dy}{dt} = x (\rho - z) - y, \quad \frac{dz}{dt} = x y - \beta z.$$

The defaults $\sigma = 10$, $\rho = 28$ and $\beta = 8/3$ are the classic chaotic values. The path circles around two centre points, which are found by setting all three speeds to zero:

$$x = y = \pm \sqrt{\beta (\rho - 1)} \approx \pm 8.49, \quad z = \rho - 1 = 27.$$

Any small cloud of starting points shrinks in volume at the constant rate $\sigma + 1 + \beta = 13.67$, so all paths are drawn onto a thin, folded shape, called the Lorenz **attractor**. You can see it on the left of the figure.

The code computes the path in small time steps of `dt`, with the classic fourth-order **Runge–Kutta** method (RK4). This method combines four estimates of the speed in each step. For a small step $\Delta$, the error of a single step is proportional to $\Delta^5$. Because the system is chaotic, the computed path still departs from the true path after a while. It keeps the character of the motion, not the exact history.

![The attractor, and the audio output for two time steps](figures/lorenz.png)

### `dt` sets the pitch

`to_audio` makes one time step per sample. The system therefore moves through $\Delta f_s$ units of its own time in each second of sound. One loop around a centre takes about 0.75 units with the default settings (I measured the average time between peaks of $z$). The main frequency is therefore about

$$f \approx \frac{\Delta f_s}{0.75}, \quad \text{so choose} \quad \Delta = \frac{0.75 f}{f_s}.$$

I tested the formula with targets of 55 and 110 Hz, and measured 54.0 and 109.3 Hz.

**Limitation:** a natural-looking choice, `dt=1/44100`, gives a main frequency of about 1.3 Hz. That is far below the lowest pitch that people hear (about 20 Hz). In a 3-second test, at most about 0.1% of the signal's power was above 20 Hz, and most of that came from the sudden start and end of the clip. It is a good speed for a control signal, but as sound it is almost silent. The right side of the figure compares it with a step chosen for 55 Hz. The default `dt=0.01` gives about 590 Hz.

**Limitation:** the pitch is only approximate, because each loop takes a slightly different time. A larger `dt` is also less accurate, and a much larger one makes the calculation fail.

### What the code does

- `integrate(n_steps)` returns the path as an array with three columns.
- `to_audio(duration, axis)` plays one of the variables (0 is $x$, 1 is $y$, 2 is $z$) as mono. `to_stereo(duration, axes)` plays two, by default $x$ on the left and $y$ on the right.
- The loudest sample is scaled to 1, but the average is not removed. **Limitation:** $z$ is always positive after the first moments, with an average of about 24, so `axis=2` has a large offset. Subtract the average before you use it. The variables $x$ and $y$ are centred on zero in the long run.
- `to_control(n_steps)` scales each variable separately so that it runs from 0 to 1.
- **The object remembers its position.** A second call continues from where the first one ended. Create a new object to start again. There is no `seed`, because there is no randomness; use a different `state` for a different path.

---

## Example

```python
import numpy as np

from ession import Audio, LogisticMap, LorenzAttractor

SR = 44100

# A growling tone at about 55 Hz. The system is the oscillator.
growl = LorenzAttractor(dt=0.75 * 55 / SR).to_stereo(duration=3.0)
growl.data = np.tanh(3 * growl.data)
growl.normalize(0.9).write("audio/docs/12_growl.wav")

# The logistic map as a step sequencer: choose a slice of a loop per step.
source = Audio.read("audio/example_1.wav")  # replace with your own loop
bar = source.trim(0.0, 2.0)
size = len(bar) // 16
slices = [bar.data[i * size : (i + 1) * size] for i in range(16)]

pieces = []
for r in [3.2, 3.5, 3.9, 3.5, 3.2]:  # order, chaos, order
    values = LogisticMap(r, x0=0.4).to_control(116)[100:]  # drop the start
    chosen = [int(v * 16) for v in values]
    print(r, chosen)
    pieces += [slices[i] for i in chosen]
Audio(np.concatenate(pieces), source.sample_rate).write("audio/docs/12_steps.wav")
```

The code calculates one step at a time in Python, so long Lorenz sounds take a few seconds to compute.

## Harsh but organized

- **Travel through $r$.** The list in the example goes from 2 repeating slices to 4, then to chaos, and then back. The listener hears a loop break up and recover.
- **Stay near the edge.** Values of $r$ just above 3.57, and just below 3.828, give patterns that almost repeat. These are often more interesting than full chaos at $r = 4$.
- **Use Lorenz for paired controls.** The three variables come from one motion, so they belong together. Let $x$ move the position between the speakers and $z$ the distortion. The switches between the two centres then sound like deliberate gestures.
- **Growl under a strict beat.** The 55 Hz tone is rough and unstable in pitch. Cut it into notes with a Euclidean rhythm to give it a clear order in time.

## References

- R. M. May, "Simple Mathematical Models with Very Complicated Dynamics", *Nature* 261, 1976, pp. 459–467. [doi:10.1038/261459a0](https://doi.org/10.1038/261459a0).
- M. J. Feigenbaum, "Quantitative Universality for a Class of Nonlinear Transformations", *Journal of Statistical Physics* 19, 1978, pp. 25–52. [doi:10.1007/BF01020332](https://doi.org/10.1007/BF01020332).
- E. W. Weisstein, ["Logistic Map"](https://mathworld.wolfram.com/LogisticMap.html), *MathWorld*, for the values of $r$ given above.
- E. N. Lorenz, "Deterministic Nonperiodic Flow", *Journal of the Atmospheric Sciences* 20(2), 1963, pp. 130–141. [doi:10.1175/1520-0469(1963)020<0130:DNF>2.0.CO;2](https://doi.org/10.1175/1520-0469%281963%29020%3C0130:DNF%3E2.0.CO;2).
- C. Sparrow, *The Lorenz Equations: Bifurcations, Chaos, and Strange Attractors*, Springer, 1982. [doi:10.1007/978-1-4612-5767-7](https://doi.org/10.1007/978-1-4612-5767-7).
- J. Pressing, "Nonlinear Maps as Generators of Musical Design", *Computer Music Journal* 12(2), 1988, p. 35. [doi:10.2307/3679940](https://doi.org/10.2307/3679940).
- R. Bidlack, "Chaotic Systems as Simple (but Complex) Compositional Algorithms", *Computer Music Journal* 16(3), 1992, p. 33. [doi:10.2307/3680849](https://doi.org/10.2307/3680849).
