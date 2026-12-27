# 4. Euclidean rhythms

Previous: [Notes, pitch and sequences](03-notes-pitch-and-sequences.md) · [Index](README.md) · Next: [Grain clouds](05-grain-clouds.md)

## The idea

Take a bar with a fixed number of equal **steps**, for example 16 sixteenth notes. Choose how many of them should sound; these are the **pulses**. A Euclidean rhythm places the pulses as evenly as possible. When the pulses do not divide the steps exactly, "as evenly as possible" gives an uneven pattern, and that small unevenness is what makes it groove.

For example, 3 pulses over 8 steps gives `x..x..x.`, where `x` is a pulse and `.` is a silent step.

## Why a musician would use it

Two numbers give you a complete rhythm that already sounds organized. Toussaint showed that many traditional rhythms have this form: 3 over 8 is the Cuban *tresillo* and 5 over 8 is the *cinquillo*. In electronic music, you can layer several Euclidean patterns with different numbers of pulses to get a complex rhythm in which every layer is simple.

![Euclidean patterns for several numbers of pulses over 16 steps, and 5 over 16 drawn on a circle](figures/euclidean.png)

## The mathematics

Let $k$ be the number of pulses and $n$ the number of steps, with $0 \le k \le n$.

### Only two gap lengths

The gaps between neighbouring pulses, measured in steps around the repeating cycle, are $k$ whole numbers that add up to $n$. If they are as equal as possible, each gap is either $\lfloor n/k \rfloor$ or $\lceil n/k \rceil$ ($n/k$ rounded down or up). Let $L$ be the number of long gaps when $n/k$ is not a whole number. Then

$$(k - L) \lfloor n/k \rfloor + L (\lfloor n/k \rfloor + 1) = n, \quad \text{so} \quad L = n - k \lfloor n/k \rfloor = n \bmod k.$$

For 5 over 16 there is $16 \bmod 5 = 1$ long gap of 4 steps, and there are four short gaps of 3 steps. The circle in the figure shows them.

### Spreading the long gaps too

Two gap lengths are not enough, because the long gaps could be bunched together. A formula that spreads both the pulses and the long gaps is: step $i$ is a pulse when

$$(i k) \bmod n \lt k, \quad i = 0, 1, \dots, n - 1.$$

To see why, imagine a line that rises by $k/n$ at each step. The rule marks each step at which the line has just reached or passed a whole number.

The code does not use this formula. It uses the **Bjorklund algorithm**:

1. Make $k$ groups `x` and $n - k$ groups `.`.
2. Append one group from the second set to each group of the first set, for as long as both last. The groups that are left over become the new second set.
3. Repeat until at most one group is left over, then read all the groups in order.

This has the same structure as Euclid's method for finding the greatest common divisor of two numbers, which gave the rhythms their name. The two methods can start the pattern at a different step. For every $1 \le k \le n \le 32$, I checked that the code's pattern equals the formula's pattern after a rotation (a shift around the cycle).

Demaine and co-authors measure evenness by placing the steps on a circle and adding up the straight-line distances between all pairs of pulses. They prove that Euclidean rhythms are the only rhythms that make this sum as large as possible.

### Useful consequences

- **Hidden repeats.** Let $g$ be the greatest common divisor of $k$ and $n$. The pattern is a shorter pattern of $n/g$ steps, played $g$ times. So 4 over 16 is one pulse every 4 steps (the standard techno kick drum), and 6 over 16 is `x..x.x..` played twice. If $g = 1$, there is no repeat inside the bar.
- **Swapping sound and silence.** The silent steps of a Euclidean rhythm form a Euclidean rhythm too, after a rotation, with $n - k$ pulses. One pattern can therefore drive two instruments that never collide.
- **Long cycles from short ones.** Patterns with $n_1$ and $n_2$ steps line up again only after $\mathrm{lcm}(n_1, n_2)$ steps, where lcm is the least common multiple. Patterns of 16 and 12 steps line up after 48 steps, or three bars.

## What the code does

`EuclideanRhythm(pulses, steps, rotation=0)` stores the pattern in `.pattern` as a list of true and false values. Printing the object shows the `x` and `.` form. A positive `rotation` moves the starting point that many steps later in the pattern, which shifts the pattern to the left.

`generate_notes(cycles, pitch, step_duration, amplitude)` makes one note or rest per step.

- `pitch` can be a list. The pulses take pitches from the list in order, and the list starts again when it runs out. With $m$ pitches and $k$ pulses, rhythm and melody line up again after $\mathrm{lcm}(k, m) / k$ cycles. A 5-pulse rhythm with 4 pitches repeats only every 4 cycles.
- `step_duration` is in beats. The default 0.25 is a sixteenth note when the beat is a quarter note.
- **Limitation:** all pulses in a pattern have the same volume. To get accents, change the `amplitude` of the notes in the list, as the example does.
- **Limitation:** a note lasts exactly one step, even if the next steps are silent. It does not ring on until the next pulse.

## Example

Three layers at 150 beats per minute. The top layer has 12 steps against the 16 of the others, so the whole pattern lasts three bars.

```python
from ession import Audio, EuclideanRhythm, Oscillator, Sequence

TEMPO = 150


def play(rhythm, cycles, pitch, shape, release, accent=1):
    """Render a rhythm, with every pulse except each accent-th one quieter."""
    notes = rhythm.generate_notes(cycles=cycles, pitch=pitch)
    pulses = [note for note in notes if not note.is_rest]
    for i, note in enumerate(pulses):
        note.amplitude = 1.0 if i % accent == 0 else 0.5
    osc = Oscillator(shape, attack=0.001, release=release)
    return Sequence(notes, tempo=TEMPO, oscillator=osc).render()


kick = play(EuclideanRhythm(4, 16), 3, "A1", "sine", 0.08)
bass = play(EuclideanRhythm(7, 16, rotation=3), 3, ["A2", "A2", "Bb2"], "saw", 0.05, accent=3)
tick = play(EuclideanRhythm(5, 12), 4, "A6", "square", 0.09, accent=5)

print(EuclideanRhythm(7, 16, rotation=3))
Audio.mix(kick, bass, tick, levels=[1.0, 0.6, 0.15]).normalize(0.9).write(
    "audio/docs/04_euclid.wav"
)
```

[Page 13](13-working-with-recordings.md) shows how to place a recorded drum hit on the pulses instead of a tone.

## Harsh but organized

A Euclidean pattern contains no randomness at all, so it is a safe frame for very rough sounds. Some starting points:

- Keep the kick at 4 over 16. Give a distorted or noisy clip 5, 7 or 11 over 16. These numbers share no divisor with 16, so the pattern fills the whole bar before it repeats.
- For breakbeat movement, keep the pattern and change only `rotation` every few bars. The spacing stays the same, but it lands differently against the kick.
- To build intensity, raise the number of pulses over time: 3, 5, 7, 9, 11, 13. Each stage is as even as it can be, so it sounds denser rather than more confused.

## References

- G. Toussaint, "The Euclidean Algorithm Generates Traditional Musical Rhythms", *Proceedings of BRIDGES: Mathematical Connections in Art, Music and Science*, Banff, 2005, pp. 47–56. [PDF](https://cgm.cs.mcgill.ca/~godfried/publications/banff.pdf). The examples of traditional rhythms and the description of Bjorklund's algorithm come from this paper.
- E. D. Demaine, F. Gomez-Martin, H. Meijer, D. Rappaport, P. Taslakian, G. T. Toussaint, T. Winograd and D. R. Wood, "The Distance Geometry of Music", *Computational Geometry* 42(5), 2009, pp. 429–454. [doi:10.1016/j.comgeo.2008.04.005](https://doi.org/10.1016/j.comgeo.2008.04.005), [free version](https://arxiv.org/abs/0705.4085).
- E. Bjorklund, "The Theory of Rep-Rate Pattern Generation in the SNS Timing System", technical note SNS-NOTE-CNTRL-99, Spallation Neutron Source, 2003. I confirmed that this note exists from papers that cite it, but I did not read the original.
