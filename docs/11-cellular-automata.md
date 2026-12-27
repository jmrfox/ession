# 11. Cellular automata

Previous: [Random walks](10-random-walks.md) · [Index](README.md) · Next: [Chaos](12-chaos.md)

## The idea

Take a row of cells, each either on (1) or off (0). To make the next row, look at each cell and its two neighbours, and use a fixed rule to decide whether the cell is on or off. Repeat this, and write the rows below each other. This is a **cellular automaton**. Very small rules can make surprisingly rich pictures: regular, fractal (the same shape repeated at smaller and smaller sizes), or apparently random. There is no chance involved, because the same first row always gives the same picture.

`CellularAutomaton` makes the picture and turns it into sound in three ways: as a waveform, as a picture of frequencies, or as a rhythm.

## Why a musician would use it

The picture contains order at several sizes, such as triangles, stripes and repeating blocks. When you turn it into sound or rhythm, you get material that is complicated but follows a rule. Miranda has used cellular automata both to make sounds and to make musical forms.

![Rules 30, 54, 90 and 110, each started from one live cell](figures/automata.png)

## The mathematics

### Rule numbers

Let $c_i^t$ be cell $i$ in generation $t$. A cell and its two neighbours form a three-digit binary number from 0 to 7:

$$v = 4 c_{i-1}^t + 2 c_i^t + c_{i+1}^t.$$

A rule must give an answer, 0 or 1, for each of the eight values of $v$. These eight answers form an eight-digit binary number $R$, so there are $2^8 = 256$ rules. The new cell is digit number $v$ of $R$:

$$c_i^{t+1} = \left\lfloor \frac{R}{2^v} \right\rfloor \bmod 2.$$

For example, rule 30 is $00011110$ in binary, so a cell becomes 1 when $v$ is 1, 2, 3 or 4. Wolfram introduced this numbering.

The code treats the row as a ring: the last cell is a neighbour of the first. **Difference from the textbook:** the theory usually assumes an endless row. Here, a pattern that started in the middle meets itself after about half the width in generations. In addition, a ring of $W$ cells has only $2^W$ possible rows, so every automaton must repeat in the end, although for large $W$ this can take far longer than you will ever run it.

### Four rules worth knowing

- **Rule 90** sets each cell to 1 when exactly one of its neighbours is 1. From one live cell it draws the Sierpinski triangle, a fractal. The number of live cells varies strongly from row to row, so its density "breathes". **Limitation:** if the width is a power of two, such as 256, the pattern erases itself. Every row from generation $W/2$ onwards is empty, *whatever the starting row is*. The reason is that $2^k$ steps of rule 90 have the same effect as one step that looks $2^k$ cells to each side. With $2^k = W/2$, both sides are the same cell on the ring, and "exactly one of them" is never true. The default width is 257 for this reason, and I checked that the pattern then still lives after 3,000 generations. Rules 60 and 102 have the same weakness, and die after at most $W$ generations.
- **Rule 30** looks random in the middle and has diagonal stripes on its left side.
- **Rule 54** makes a regular weave.
- **Rule 110** produces regular backgrounds with moving, colliding shapes. Cook proved that it can carry out any computation, if it is given a suitable starting row.

### Way 1: `to_waveform`

All rows are joined into one long list, and 0 and 1 become $-1$ and $+1$. With $W$ cells per row and $G$ generations, the result has $W G$ samples. Rows that resemble each other make the wave nearly repeat every $W$ samples, so you hear a pitch at

$$f = \frac{f_s}{W}.$$

The default width of 257 gives 172 Hz. To aim for a note, choose $W = f_s / f$, rounded. The timbre comes from the pattern in the row, and it changes as the rows change.

**Limitation:** if most cells are off, most samples are $-1$. The wave is then far from centred on zero. I measured an average of $-0.85$ for rule 90 with 200 generations of 257 cells. This offset is inaudible, but it uses up level and causes a click at the start and end. Subtract the average, as the example does.

### Way 2: `to_spectral`

Here the picture is read as a **spectrogram**: rows are moments in time, and cells are frequencies. Let $H$ be `hop_length`, the number of samples from one row to the next. A cell that is on adds a component with strength 1 and a random phase (starting angle). Cell $k$ stands for the frequency

$$f_k = \frac{k f_s}{2 (W - 1)}, \quad k = 0, \dots, W - 1,$$

so the first cell is 0 Hz and the last is $f_s / 2$. I confirmed this formula by measuring the output for single cells. Each row becomes a short piece of sound of $W$ samples. The pieces are multiplied by a Hann window $w$, added together with spacing $H$, and divided by the sum of the squared windows:

$$x[n] = \frac{\sum_t x_t[n] w[n - t H]}{\sum_t w[n - t H]^2}.$$

The result has $(G - 1) H$ samples when $W$ is even and one more when $W$ is odd, and it is scaled to a peak of 1.

**The pieces must overlap.** Near the edges of each piece the window is almost zero. If no other piece covers that place, the formula divides by almost nothing, which makes tall spikes, and if $H \gt W$ there is silence between the pieces as well. The code therefore accepts only $H \le W/2$, and the default is $H = \lfloor W/4 \rfloor$. With $W = 257$, $H$ is 64. For rule 30 with 200 rows, about 5% of the samples are then below 1% of the peak, which is normal for a wave that keeps crossing zero.

Because the frequencies are spaced evenly, and not by musical intervals, a dense picture sounds like metallic noise. Because the phases are random and unrelated from row to row, even a cell that stays on does not give a pure tone.

**Limitation:** at the default width, rows pass quickly. Each lasts $H / f_s$ seconds, which is 1.5 milliseconds for $H = 64$, so 200 rows last only 0.29 seconds. To hear the shape of the picture, use a larger width. With $W = 2048$, the default $H$ is 512 and a row lasts 11.6 milliseconds.

![The same 200 rows of rule 90 as sound: a short, broad burst with 257 cells, and a clear shape with 2048 cells](figures/automata_spectral.png)

### Way 3: `to_note_triggers`

This follows one cell down the generations and returns a list of true and false values, one per step. The four rules, started from one live cell, give these patterns for the starting cell (32 cells, 32 generations):

| Rule | First 16 steps of the starting cell | Musical use |
| --- | --- | --- |
| 30 | `xx.xxx..xx...x.x` | irregular; no repeat within 32 steps |
| 54 | `xx..xx..xx..xx..` | strict, repeats every 4 steps |
| 90 | `x...............` | one hit only; use a neighbouring cell instead |
| 110 | `xxxxxxxxxxxxxxxx` | always on; use a cell to its left instead |

The default is the middle cell, `cell_index=width // 2`, which is also the cell that starts alive. **Limitation:** as the table shows, the middle cell is a poor choice for rules 90 and 110. A cell far from the middle stays silent until the pattern reaches it, which takes one generation per cell.

## What the code does

- `run(generations, initial)` returns the picture as an array of 0s and 1s, with one row per generation. The first row is the starting row.
- **Limitation:** `seed` does not make the starting row random. By default the row has a single live cell. For a random start, pass `initial=ca.random_initial(density)`. The seed affects only that function and the phases in `to_spectral`.
- Your own `initial` must have exactly `width` values, each 0 or 1. Anything else gives an error.
- A Game of Life, or any other two-dimensional automaton, is not included.

## Example

```python
import numpy as np

from ession import Audio, CellularAutomaton

SR = 44100

# Way 1: a buzzing low tone from rule 90 at about 55 Hz.
width = round(SR / 55)
tone = CellularAutomaton(rule=90, width=width).to_waveform(generations=110)
tone.data -= tone.data.mean()  # centre the wave on zero
tone.normalize(0.9).write("audio/docs/11_waveform.wav")

# Way 2: a spectral texture with rows that are slow enough to hear.
start = np.zeros(2048, dtype=np.uint8)
start[100] = 1  # start low, at about 1080 Hz
texture = CellularAutomaton(rule=90, width=2048, seed=1).to_spectral(
    generations=300, initial=start
)
texture.normalize(0.9).write("audio/docs/11_spectral.wav")
print(tone, texture)

# Way 3: rhythms for three instruments from neighbouring cells.
ca = CellularAutomaton(rule=30, width=64)
for offset in range(3):
    steps = ca.to_note_triggers(16, cell_index=32 + offset)
    print(offset, "".join("x" if s else "." for s in steps))
```

## Harsh but organized

- **Rule choice is the control for order.** Rules 54 and 90 give structure that you can hear. Rule 30 is close to coin tossing, so use it for a pattern that you then repeat, not for a long stream.
- **Freeze a rhythm.** Take 16 steps from a rule and loop them. Neighbouring cells are related through the rule, so they give patterns for several instruments that belong together.
- **Use the tone as a bass.** `to_waveform` with rule 90 gives a hard, digital buzz at a fixed pitch whose brightness changes in a fractal pattern. The harshness is in the timbre, and the pitch stays put.

## References

- S. Wolfram, "Statistical Mechanics of Cellular Automata", *Reviews of Modern Physics* 55(3), 1983, pp. 601–644. [doi:10.1103/RevModPhys.55.601](https://doi.org/10.1103/RevModPhys.55.601).
- M. Cook, "Universality in Elementary Cellular Automata", *Complex Systems* 15(1), 2004, pp. 1–40. [Abstract and PDF](https://www.complex-systems.com/abstracts/v15_i01_a01/).
- E. R. Miranda, "Cellular Automata Music: From Sound Synthesis to Musical Forms", in *Evolutionary Computer Music*, Springer, pp. 170–193. [doi:10.1007/978-1-84628-600-1_8](https://doi.org/10.1007/978-1-84628-600-1_8).
- D. W. Griffin and J. S. Lim, "Signal Estimation from Modified Short-Time Fourier Transform", *IEEE Transactions on Acoustics, Speech, and Signal Processing* 32(2), 1984, pp. 236–243. [doi:10.1109/TASSP.1984.1164317](https://doi.org/10.1109/TASSP.1984.1164317). It describes how to turn a spectrogram without phases into sound. Their method improves the phases step by step; `ession` does not do this.
- SciPy manual, [`scipy.signal.istft`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.istft.html), the function that the code calls.
