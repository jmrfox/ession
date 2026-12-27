# 6. Markov chains

Previous: [Grain clouds](05-grain-clouds.md) · [Index](README.md) · Next: [Tone graphs](07-tone-graphs.md)

## The idea

A **Markov chain** is a rule for choosing what comes next, in which the chances depend only on what is happening now. You list the possible **states**, which here are pitches and rests. For each state you write down how likely each next state is. The chain then walks from state to state, choosing at random with those chances.

## Why a musician would use it

A chain gives you variations in a style. The table of chances says which moves are normal, which are rare and which never happen, so every walk is different but follows the same habits. You can also learn the table from a melody that you like. Hiller and Isaacson already used such chains in the 1950s, in the experiments described in their book on composing with a computer.

![A transition matrix, and how much freedom a chain has at different temperatures](figures/markov.png)

## The mathematics

### The transition matrix

Let there be $S$ states. The **transition matrix** $P$ has one row and one column per state. Its entry $P_{ij}$ is the probability that state $j$ comes next when the current state is $i$:

$$P_{ij} = \Pr(X_{t+1} = j \mid X_t = i), \quad \sum_{j=1}^{S} P_{ij} = 1.$$

Here $X_t$ is the state at step $t$. You may give the code any weights that are zero or positive, because it divides each row by its sum. So `[1, 5, 3, 1]` and `[0.1, 0.5, 0.3, 0.1]` mean the same. **Limitation:** negative weights are not checked when the chain is created. Usually they cause an error only later, when a walk uses that row. In some cases there is no error at all: a row whose weights add up to zero, such as `[1, -1]`, is silently replaced by equal chances.

### What happens in the long run

The chance of moving from $i$ to $j$ in exactly $t$ steps is the entry in row $i$ and column $j$ of $P^t$, the matrix multiplied by itself. If every state can be reached from every other, then the share of time spent in each state settles to values $\pi_1, \dots, \pi_S$ that do not depend on the start. They solve

$$\pi_j = \sum_{i=1}^{S} \pi_i P_{ij}, \quad \sum_{i=1}^{S} \pi_i = 1.$$

This is the **stationary distribution**. For the matrix in the figure it is 34% C3, 30% E3, 27% G3 and 9% rest. This tells you which note will feel like home, before you listen.

A state that can follow itself with probability $P_{ii}$ lasts $1 / (1 - P_{ii})$ steps on average each time it is entered. Raise $P_{ii}$ to get repeated notes.

### How organized is a chain?

**Entropy** measures how uncertain a choice is, in **bits**. One bit is the uncertainty of a fair coin toss. For a chain, the average uncertainty of each next step is the **entropy rate**

$$H = - \sum_{i=1}^{S} \pi_i \sum_{j=1}^{S} P_{ij} \log_2 P_{ij},$$

where a term with $P_{ij} = 0$ counts as zero. The smallest value, 0, means that every move is fixed. The largest possible value, $\log_2 S$, means that every state is always equally likely. The matrix in the figure has $H = 1.68$ bits out of a possible 2, so it is nearly free. For music that should sound organized, aim much lower.

There is a simple control for this. Choose a number $\tau \gt 0$, called the **temperature**, and replace each entry by

$$P_{ij}^{(\tau)} = \frac{P_{ij}^{1/\tau}}{\sum_{m} P_{im}^{1/\tau}}.$$

With $\tau = 1$ nothing changes. With a small $\tau$, the most likely move in each row wins almost every time, and the chain falls into a short repeating phrase. With a large $\tau$, all moves that were possible become equally likely. In the figure, the curve does not reach 0 on the left, because two moves from E3 are exactly equally likely and remain a coin toss. It does not reach 2 on the right, because the rest never follows itself. The temperature control is not part of the library, but the example shows that it is one line of code.

### Learning from a melody

`MarkovChain.from_sequence(states, observed)` counts how often each move occurs. If $c_{ij}$ is the number of moves from $i$ to $j$, then

$$P_{ij} = \frac{c_{ij}}{\sum_m c_{im}}.$$

This choice of $P$ gives the observed melody the highest probability (it is the **maximum likelihood** estimate).

## What the code does

- `walk(n_steps, start)` returns a list of states. `start` is the position in the list `states` (0 for the first), not a pitch. Without it, the start is random, with all states equally likely.
- `generate_notes` and `generate_audio` turn a walk into notes of equal length. **Limitation:** the chain chooses pitches only. All durations and volumes are the same. To add rhythm, pass the walk to `EuclideanRhythm` as its `pitch` list.
- **Difference from the textbook:** a row of zeros has no valid probabilities. The code replaces it with equal chances for every state, including the state itself. This happens in `from_sequence` when a state is seen only at the end of the melody, or never. It can create moves that your melody never made.
- In `from_sequence`, moves that involve a pitch missing from `states` are ignored.
- **Limitation:** the chain remembers only one step. It copies the typical moves of a melody, but not its phrases or form. If each state stands for a whole bar or drum pattern instead of one note, one step of memory reaches much further.
- The chain keeps its random number generator, so a second `walk` on the same object gives a different result. Create a new chain with the same `seed` to repeat the first one.

## Example: four bars, from strict to free and back

```python
import numpy as np

from ession import Audio, EuclideanRhythm, MarkovChain, Oscillator

riff = ["E2", "E2", "G2", "E2", "Bb2", "A2", "G2", "E2",
        "E2", "E2", "G2", "E2", "F2", "F2", "E2", "E2"]
states = ["E2", "F2", "G2", "A2", "Bb2"]
learned = MarkovChain.from_sequence(states, riff)
print(learned.matrix.round(2))


def with_temperature(chain, tau, seed):
    """Small tau follows the strongest moves; large tau evens them out."""
    return MarkovChain(chain.states, chain.matrix ** (1 / tau), seed=seed)


rhythm = EuclideanRhythm(11, 16)
saw = Oscillator("saw", attack=0.002, release=0.03)
bars = []
for bar, tau in enumerate([0.2, 0.7, 1.5, 0.2]):
    walk = with_temperature(learned, tau, seed=bar).walk(11, start=0)
    print(tau, walk)
    bars.append(rhythm.generate_audio(pitch=walk, tempo=140, oscillator=saw))

Audio.concatenate(*bars).normalize(0.9).write("audio/docs/06_markov.wav")
```

## Harsh but organized

- **Start the matrix from a cycle.** Write a fixed riff as a chain in which each state has one certain successor. Its entropy is 0. Then move a little probability to other states. You get your riff with occasional surprises.
- **Use drum patterns or slices as states.** `states` can hold any values if you use only `walk`, and not `generate_notes`. For example, let the states be the numbers of the slices of a drum break. [Page 14](14-harsh-but-organized.md) shows how to put chosen slices back on the beat grid.
- **Move the temperature slowly.** One rise and fall over 16 bars is a process that a listener can follow. A constantly high temperature is only disorder.

## References

- C. E. Shannon, "A Mathematical Theory of Communication", *Bell System Technical Journal* 27, 1948, pp. 379–423 and 623–656. [doi:10.1002/j.1538-7305.1948.tb01338.x](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). This paper introduced entropy in this sense, including for sources of the Markov kind.
- T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd edition, Wiley, 2005. [doi:10.1002/047174882X](https://doi.org/10.1002/047174882X).
- C. Ames, "The Markov Process as a Compositional Model: A Survey and Tutorial", *Leonardo* 22(2), 1989, p. 175. [doi:10.2307/1575226](https://doi.org/10.2307/1575226).
- L. A. Hiller and L. M. Isaacson, *Experimental Music: Composition with an Electronic Computer*, McGraw-Hill, 1959.
