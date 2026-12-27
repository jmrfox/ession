# 8. L-systems

Previous: [Tone graphs](07-tone-graphs.md) · [Index](README.md) · Next: [Poisson events](09-poisson-events.md)

## The idea

An **L-system** (Lindenmayer system) rewrites a text again and again. You give a starting text, called the **axiom**, and rules such as "replace every `F` by `F+F`". In each round, all characters are replaced at the same time. The text grows, and large parts of it resemble small parts, as the branches of a fern resemble the whole fern. This property is called **self-similarity**.

To make music, `ession` reads the final text from left to right as instructions: play a note, go up a step, make notes shorter, and so on.

## Why a musician would use it

Music often repeats at several scales: a motif inside a phrase, a phrase inside a section. An L-system produces this kind of structure from a very small rule. It has no randomness, so the same rule always gives the same melody. Prusinkiewicz proposed reading L-systems as musical scores in 1986.

![The same L-system after 2, 3 and 4 rounds, drawn as notes](figures/lsystem.png)

## The mathematics

### Growth

Let $c_t$ be the list of counts of each character after $t$ rounds. Let $M_{ab}$ be the number of times character $a$ occurs in the text that replaces character $b$. Because every character is replaced independently,

$$c_{t+1} = M c_t, \quad \text{so} \quad c_t = M^t c_0.$$

The length of the text usually grows like $\lambda^t$, where $\lambda$ is the largest **eigenvalue** of $M$ (the factor by which repeated multiplication by $M$ eventually stretches a list of counts). When $\lambda \gt 1$, growth is exponential.

As an example, take the rule `F` → `F+F-F`. Each round triples the number of `F` characters, so there are $3^t$ of them. Each replacement adds two signs, and the total length is $2 \cdot 3^t - 1$. After 12 rounds that is 1,062,881 characters.

The code counts the characters before it builds each new text, and stops with an error if the length would pass one million. **Limitation:** `max_notes` does not prevent this error. It limits how much of the finished text is played, not how far the text grows. (The project's main README suggests otherwise.) The only remedy is to use fewer rounds.

### From position to pitch

The reader keeps a position $\delta$ on a scale, which starts at 0. `+` adds 1 and `-` subtracts 1. Let the scale have $\mu$ notes at $s_0, \dots, s_{\mu - 1}$ semitones above the root. The pitch in semitones above the starting pitch is

$$12 \left\lfloor \frac{\delta}{\mu} \right\rfloor + s_{\delta \bmod \mu}.$$

So the scale continues into higher and lower octaves. For the major pentatonic scale, `[0, 2, 4, 7, 9]`, position 5 is 12 semitones up (one octave), and position $-1$ is 3 semitones down.

A pitch outside `pitch_range` is moved by whole octaves until it fits. **Limitation:** this keeps the note name but breaks the shape of the line. A melody that climbs past the top suddenly drops by an octave.

### From level to duration

`*` and `/` count up and down a level $v$. With starting duration $d$ and `duration_factor` $\rho$ (2 by default), a note lasts $d \rho^v$ beats, limited to `duration_range`.

## What the code does

| Character | Meaning |
| --- | --- |
| `F`, `G` | Play a note at the current pitch and duration. You can choose other characters with `note_symbols`. |
| `.` | Rest for the current duration. |
| `+`, `-` | One scale step up or down. |
| `*`, `/` | Longer or shorter notes. |
| `[`, `]` | Remember the current pitch and duration, and return to them later. |
| anything else | Ignored when reading, but useful as a placeholder that grows. |

- **Difference from the usual use:** L-systems for plants are drawn as pictures, with `+` and `-` turning the pen and brackets starting a side branch. Here `+` and `-` change pitch. A bracket does not start a second voice: its notes are played in sequence, and only pitch and duration are restored afterwards.
- Every character can have a rule, including `+`, `.` and `[`.
- `scale=None` uses all 12 semitones. `MAJOR_SCALE` and `PENTATONIC_SCALE` are in `ession.generators.lsystem`. You can write any other list, such as `[0, 1, 3, 6, 7]` for a dark sound.
- **Limitation:** all notes have the same volume.

## Example 1: a melody that grows

```python
from ession import LSystem, Oscillator

system = LSystem(axiom="X", rules={"X": "F[+X][-/X]*F", "F": "F+"})
for rounds in range(4):
    text = system.expand(rounds)
    print(rounds, len(text), text[:40])

dark = [0, 1, 3, 6, 7]  # semitones above the root
audio = system.generate_audio(
    iterations=4, start_pitch="E2", scale=dark, pitch_range=(28, 64),
    tempo=140, oscillator=Oscillator("saw", attack=0.002, release=0.03),
)
print(audio)
audio.normalize(0.9).write("audio/docs/08_lsystem.wav")
```

## Example 2: a rhythm that never settles into a loop

The rules `F` → `F.` and `.` → `.F` turn each step into a pair: itself, then its opposite. The result is known as the **Thue–Morse sequence**. After $t$ rounds it has $2^t$ steps, and from the first round onwards exactly half of them are notes. It never plays the same block three times in a row, so it has structure without a fixed pulse. (I checked this property by computer for the first 1,024 steps.)

```python
from ession import Audio, EuclideanRhythm, LSystem, Oscillator

thue_morse = LSystem("F", {"F": "F.", ".": ".F"})
print(thue_morse.expand(4))  # F..F.FF..FF.F..F

noise_hit = Oscillator("square", attack=0.001, release=0.05)
top = thue_morse.generate_audio(
    iterations=6, start_pitch="E5", duration=0.25, tempo=140, oscillator=noise_hit
)
kick = EuclideanRhythm(4, 16).generate_audio(
    cycles=4, pitch="E1", tempo=140, oscillator=Oscillator("sine", release=0.08)
)
Audio.mix(kick, top, levels=[1.0, 0.25]).normalize(0.9).write("audio/docs/08_thue_morse.wav")
```

## Harsh but organized

- An L-system is the opposite of noise: a few characters describe a long piece. That makes it a good source of order for rough sounds.
- Use the text itself as a plan. Let each character of a short expansion stand for a whole bar, for example `F` for the full loop and `.` for a stripped version. The arrangement then has the same structure as the rhythm.
- Use one system for several layers, with a different `iterations` for each. The layers share their shape at different speeds.

## References

- A. Lindenmayer, "Mathematical Models for Cellular Interactions in Development", parts I and II, *Journal of Theoretical Biology* 18(3), 1968, pp. 280–299 and 300–315. [doi:10.1016/0022-5193(68)90079-9](https://doi.org/10.1016/0022-5193%2868%2990079-9).
- P. Prusinkiewicz, "Score Generation with L-systems", *Proceedings of the 1986 International Computer Music Conference*, pp. 455–457. [Abstract and PDF](http://algorithmicbotany.org/papers/score.icmc86.html).
- P. Prusinkiewicz and A. Lindenmayer, *The Algorithmic Beauty of Plants*, Springer, 1990. [doi:10.1007/978-1-4613-8476-2](https://doi.org/10.1007/978-1-4613-8476-2).
- S. Manousakis, "Non-Standard Sound Synthesis with L-Systems", *Leonardo Music Journal* 19, 2009, pp. 85–94. [doi:10.1162/lmj.2009.19.85](https://doi.org/10.1162/lmj.2009.19.85).
