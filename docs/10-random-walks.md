# 10. Random walks: Brownian motion and Ornstein–Uhlenbeck

Previous: [Poisson events](09-poisson-events.md) · [Index](README.md) · Next: [Cellular automata](11-cellular-automata.md)

## The idea

A **random walk** is a value that takes a small random step at each moment. Each new value is close to the last one, so the walk drifts instead of jumping.

- **Brownian motion** has no home. Over time it wanders as far as you like.
- The **Ornstein–Uhlenbeck process** (OU for short) is a random walk on a spring. It is always pulled back towards a central value, so it keeps moving but stays in a region.

## Why a musician would use it

The main use is as a **control signal**: a slowly changing series of numbers that moves a setting, such as volume, brightness or grain position. This is what a hand on a knob does, and it makes a static loop feel alive. Played directly as sound, both give a low rumble.

![Paths of both processes, and the control signals made from them](figures/random_walks.png)

## The mathematics

Below, $\Delta$ is the time step (`dt`), and $\xi_n$ are independent random numbers from the standard normal distribution (mean 0, variance 1).

### Brownian motion

With drift $\mu$ (`drift`) and volatility $\sigma$ (`volatility`), the code computes

$$B_n = B_{n-1} + \mu \Delta + \sigma \sqrt{\Delta} \xi_n, \quad B_0 = 0.$$

The first value returned is $B_1$, not the zero that textbooks start with. Variances of independent steps add up, so

$$\mathrm{E}[B_n] = \mu n \Delta, \quad \mathrm{Var}[B_n] = \sigma^2 n \Delta.$$

The typical distance from the start grows as the square root of time. This is also why the step contains $\sqrt{\Delta}$: with it, the spread after one second does not depend on how finely you divide the second.

The power of Brownian motion falls with frequency $f$ as $1/f^2$, which is 6 dB per octave. This is called **brown** or **red** noise. Voss and Clarke reported in 1978 that compositions whose pitches and durations came from $1/f$ noise sounded pleasing, while white noise ($1/f^0$) gave results that sounded too random, and $1/f^2$ noise gave results that sounded too correlated (too predictable). The library has no $1/f$ generator.

### Ornstein–Uhlenbeck

With pull strength $\theta$ (`theta`), centre $\mu$ (`mu`) and noise strength $\sigma$ (`sigma`), the process obeys

$$dX = \theta (\mu - X) dt + \sigma dW,$$

where $dW$ is a tiny step of Brownian motion. The first term pulls $X$ back in proportion to its distance from $\mu$. In the exact process, once the start is forgotten:

- the mean is $\mu$ and the variance is $\sigma^2 / (2 \theta)$;
- values that are $s$ seconds apart have the correlation $e^{-\theta s}$, so the process "remembers" for about $1/\theta$ seconds;
- the power is nearly level below the frequency $\theta / (2 \pi)$ and falls as $1/f^2$ above it.

So $1/\theta$ is the setting to think about: it is roughly how long one gesture lasts.

**Difference from the exact process:** the code uses the simple **Euler–Maruyama** approximation, starting from $X_0$ = `x0`:

$$X_{n+1} = X_n + \theta (\mu - X_n) \Delta + \sigma \sqrt{\Delta} \xi_n.$$

Collecting terms, each step multiplies the distance from $\mu$ by $1 - \theta \Delta$ and adds noise of variance $\sigma^2 \Delta$. The long-run variance $V$ must reproduce itself, so $V = (1 - \theta \Delta)^2 V + \sigma^2 \Delta$, which gives

$$V = \frac{\sigma^2}{2 \theta - \theta^2 \Delta}.$$

This is close to the exact value when $\theta \Delta$ is small. The product $\theta \Delta$ decides how the output behaves:

| $\theta \Delta$ | Behaviour |
| --- | --- |
| much less than 1 | a smooth drift, as intended |
| exactly 1 | no memory at all: every value is independent (white noise) |
| between 1 and 2 | jumps from side to side of $\mu$ |
| 2 or more | does not settle; above 2 it grows without limit |

## What the code does

### `to_control`: a signal between two limits

Both methods make a path $X_0, \dots, X_{N-1}$ and stretch it so that its lowest value is exactly `low` and its highest is exactly `high`:

$$\mathrm{low} + (\mathrm{high} - \mathrm{low}) \frac{X_n - \min X}{\max X - \min X}.$$

If all values are equal, the result is the middle of the range. **Limitation:** two signals of different lengths are stretched differently, and you cannot know the size of a movement before the whole signal is made.

**`OrnsteinUhlenbeck.to_control`** has the defaults `theta=1.0` and `dt=0.01`, so $\theta \Delta = 0.01$ and the signal remembers its past for about 100 values. A clear way to choose your own settings is to let `dt` be the time between control values in seconds, and `theta` be 1 divided by the length of a gesture in seconds. The defaults then mean 100 values per second and gestures of about one second. Because of the stretching, `sigma` has no effect on the control signal when `x0` equals `mu`. **Limitation:** the method `sample` has a different default, `dt=1.0`. With `theta=1.0` that is the "no memory" row of the table, so set `dt` when you call `sample` yourself.

**`BrownianMotion.to_control`** always uses $\Delta = 1$. Brownian motion looks alike at every scale, so the stretched signal wanders across the range in the same way whether it has a hundred values or a hundred thousand. A longer signal therefore moves more slowly from one value to the next. Without `drift`, `volatility` has no effect, because the stretching cancels it. With `drift`, the ratio of the two decides how much the signal resembles a straight ramp. **Limitation:** you cannot set the length of a gesture. For that, use OU.

### `to_audio`

Both classes scale the loudest sample to 1. With no drift, `volatility` therefore has no effect on the sound. For OU, the audible part of the spectrum is the same as for Brownian motion unless $\theta$ is large: the change happens at $\theta / (2 \pi)$ Hz, so $\theta = 1$ puts it at 0.16 Hz. For a rumble with body around 100 Hz, use $\theta = 2 \pi \cdot 100$, or about 628. **Limitation:** Brownian motion used as sound has much of its energy below 20 Hz, which you cannot hear but which uses up level. An OU process with a large $\theta$ and `mu=0` avoids most of this.

## Example: a hand on the volume knob

```python
import numpy as np

from ession import Audio, OrnsteinUhlenbeck

source = Audio.read("audio/example_1.wav")  # replace with your own loop
loop = source.trim(0.0, 8.0)

# Make 100 control values per second, with gestures of about half a second.
per_second = 100
n = int(loop.duration * per_second)
knob = OrnsteinUhlenbeck(theta=1 / 0.5, seed=5).to_control(
    n, dt=1 / per_second, low=1.0, high=12.0
)

# Fill in a value for every sample, and use it as the amount of distortion.
t = np.arange(len(loop)) / loop.sample_rate
drive = np.interp(t, np.arange(n) / per_second, knob)
shaped = np.tanh(drive[:, np.newaxis] * loop.data)
Audio(shaped, loop.sample_rate).normalize(0.9).write("audio/docs/10_drive.wav")
print("drive goes from", knob.min(), "to", knob.max())
```

The notes and their timing do not change. Only the roughness moves.

## Harsh but organized

- Use a walk to move **one setting of an organized sound**. This is the clearest case of randomness as a process and not as the sound itself.
- **Hold the value for a musical length.** Take one value per beat or per bar, with `np.repeat`, to get stepped changes that agree with the rhythm.
- **Match the memory to the phrase.** With $1/\theta$ equal to four bars, the listener hears one long movement. With $1/\theta$ equal to a sixteenth note, the same process sounds nervous.
- For an industrial drone, play an OU rumble with $\theta$ around 600 quietly under a loop, and lower it on each kick.

## References

- G. E. Uhlenbeck and L. S. Ornstein, "On the Theory of the Brownian Motion", *Physical Review* 36, 1930, pp. 823–841. [doi:10.1103/PhysRev.36.823](https://doi.org/10.1103/PhysRev.36.823).
- D. J. Higham, "An Algorithmic Introduction to Numerical Simulation of Stochastic Differential Equations", *SIAM Review* 43(3), 2001, pp. 525–546. [doi:10.1137/S0036144500378302](https://doi.org/10.1137/S0036144500378302). It explains the Euler–Maruyama method.
- R. F. Voss and J. Clarke, "'1/f noise' in music: Music from 1/f noise", *Journal of the Acoustical Society of America* 63(1), 1978, pp. 258–263. [doi:10.1121/1.381721](https://doi.org/10.1121/1.381721).
