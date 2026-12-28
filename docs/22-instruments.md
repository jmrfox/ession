# 22. Instruments made from recordings

Previous: [Song kits](21-song-kits.md) · [Index](README.md)

## The idea

A piece of metal, an alarm bell or a string **rings**: after a hit it goes on sounding at certain frequencies. ession can measure these frequencies in a recording and play them like an instrument. A recording of a metal spring then becomes a drum kit, a bass line or a slow chord. The frequencies are measured in a recording, and what strikes them is a recorded hit.

**What does not come from a recording:** the ringing itself is calculated. It is a sum of fading sine waves (the simplest kind of wave) with the measured frequencies and starting positions. Their strengths and fading times start from the measured ones, but the settings change them: `decay` shortens long tones, and `brightness` makes high tones stronger and longer. The overtones that `roughness` adds, the notes of a bass line or a chord, and a rhythm from a pattern generator are calculated too. There is no invented noise, click or drum sound.

## Why a musician would use it

A sampler plays a recording faster or slower to get other notes, and the length of the sound changes too. Here the note, the length and the brightness are separate. You can also let one recording strike another, for example a drum loop that is played on a factory alarm. The rhythm of the drum loop stays, and the sound is that of the alarm.

## Which recordings are suitable

`judge(recording)` answers this by measurement.

| Value | Meaning |
| --- | --- |
| `clarity` | The share of the energy that lies in clear tones, from 0 to 1. A recording is **suitable** from 0.5. |
| `tones` | How many tones share the energy. |
| `fading` | The seconds in which the tones become 60 decibels weaker, which is one thousandth. |
| `uses` | How well the recording fits `drums`, `bass`, `chords` and `driven`, from 0 to 1. |

Many tones sound like metal and fit drums. A few tones give a clear note and fit a bass. Tones that last long fit chords. In my test, springs, alarms, a guitar and a drone were suitable, and drum loops, techno kicks and a breathing machine were not. **Limitation:** the borders in this judgement were chosen from 15 recordings and not from listening tests, so it can be wrong for others.

## Four ways to play

| Method | What you hear |
| --- | --- |
| `drums(rhythm)` | A pattern on a low, a middle and a high sound of the instrument. |
| `bass(rhythm)` | A line of low notes. Each note ends where the next one starts. At least half of the energy lies below 200 hertz. |
| `chords(length)` | Slow chords that fade into each other. With `changes=1` it is a drone. They are kept sounding by the ringing part of the recording, or by a loop given as `leader`. |
| `driven(loop)` | Everything in another loop strikes the instrument. |

A `Rhythm` says when the notes start. `Rhythm.from_loop(loop)` takes the times of the hits in a loop that leads, to about 2 milliseconds, and these hits also strike the instrument. **Limitation:** the loop needs at least 4 clear hits, or an error says that it cannot lead. `Rhythm.from_pattern(step, bars, rate, seed, style)` uses the pattern generators, with the styles `breakbeat`, `techno` and `euclid` ([Euclidean rhythms](04-euclidean-rhythms.md)). The start of a sound of the instrument itself is then the striker. `thinned(0.5)` keeps the stronger half of the notes.

The notes of one instrument fit each other, but they are not tuned to a key that other sounds share.

## The settings

| Setting | Meaning |
| --- | --- |
| `brightness` | How strong the sound is above 4000 hertz. |
| `roughness` | How far the peaks of the wave are flattened. This is a gentle distortion, and 0 switches it off. |
| `attack` | How much of the recorded hit is heard at the start of each note. Its balance of low and high is evened out, and in `drums` and `bass` a leader's hit is also roughened. For chords, how suddenly they start. |
| `decay` | The longest time in seconds in which a tone fades by 60 decibels. |
| `width` | How far neighbouring tones are spread to the left and right. |

The usual values are bright and rough, because a listener called the first instruments "too dull" and "not harsh enough".

## In a song kit

A [song kit](21-song-kits.md) contains a few of these sounds, in the group **Instrument**: about one for every nine other sounds, which gives 4 to 6. In a loop of 8 bars, 4 bars are played and then repeated with one small change, as in all other loops. **Limitation:** a bass that is already very harsh and even sometimes has no change that can be heard. It is then dropped, and another sound takes its place. The program measures which recordings are suitable and spreads its choice over them. If you marked structural recordings, one of them leads in about 70 percent of these sounds, with its hits in their order. A recording with too few clear hits leads no drums and no bass line. It can still strike an instrument or move its chords.

## Example

```python
from ession import Audio
from ession.instrument import Instrument, Rhythm, Tone, judge
from ession.looplab.render import step_samples

recording = Audio.read("audio/example_1.wav")  # use a recording of metal or a bell here
print(judge(recording))

rate = 44100
step = step_samples(160, rate)  # samples in a sixteenth note at 160 beats per minute
instrument = Instrument.from_recording(recording, rate)
rhythm = Rhythm.from_pattern(step, bars=4, rate=rate, seed=1, style="breakbeat")

instrument.drums(rhythm, seed=1).write("audio/docs/instrument_drums.wav")
instrument.bass(rhythm.thinned(0.5), Tone(roughness=0.9, decay=0.7), seed=2).write("audio/docs/instrument_bass.wav")
instrument.chords(rhythm.length, seed=3).write("audio/docs/instrument_chords.wav")
```

The same recording, settings and seed always give the same sound. Another seed gives other notes, and for `drums` and `driven` another measured place or pitch. The end of every result leads into its start.

## The mathematics

### Tones that fade

One ringing tone is a wave that becomes weaker at a steady rate. With the frequency $f$, the strength $a$, the starting position in the wave $\varphi$ and the fading time $d$, it is

$$x(t) = a \cdot 10^{-3t/d} \cos(2 \pi f t + \varphi).$$

After $d$ seconds the factor is $10^{-3}$, which is one thousandth or 60 decibels less. Such a tone is called a **mode**. The program looks for up to 120 of them at each of up to three places, with a method called ESPRIT. It uses this fact: a moment later, a sum of such tones is the same sum again, with every tone turned and shrunk by a fixed factor. The factors can be calculated from the recording, and each one gives an $f$ and a $d$.

### Striking

Let $h(t)$ be the sum of all modes. This is what the instrument would answer to one very short click. A recorded hit $s$ is a long row of clicks of different strength, one for each sample, and every click starts its own copy of $h$:

$$y(t) = \sum_{u} s(u) \, h(t - u).$$

This is a **convolution**. What rings past the end of the loop is added to its start, so there is no gap and no click.

### Another note

To play another note, every $f$ is multiplied by the same number. One semitone is the factor $2^{1/12}$. The tones of metal are not whole multiples of one frequency, and because all of them move by the same factor, this metallic character stays.

### Roughness

Each sample $x$ is replaced by $\tanh(g x + 0.2) - \tanh(0.2)$. The function $\tanh$ is a curve that is nearly straight for small values and flat for large ones, so it rounds the peaks. A rounded wave contains new frequencies: multiples of each tone, and sums and differences of several tones. The factor $g$ raises the level by up to 24 decibels. The calculation uses four times the sample rate, because new frequencies that are too high to be stored would otherwise come back as wrong tones.

### Brightness

In recorded metal, high tones usually fade first. Here the fading time of each mode is multiplied by $(f / f_0)^{0.8b}$, where $f_0$ is the strongest mode and $b$ is `brightness`, and then limited to `decay`. High tones therefore last longer than in the recording. Finally the range above 4000 hertz is raised or lowered until its energy lies $42 - 36b$ decibels below the whole. **Limitation:** it is raised by at most 12 decibels, so a very dull recording stays a little duller than the setting asks for. The steps after this one change the balance a little.

### The last steps

These steps follow in this order:

1. **Single high tones.** Above 1500 hertz, the range is divided into twelfths of an octave. A part with more than 4 percent of the energy is lowered, by at most 26 decibels, because a long high tone soon becomes painful.
2. **Both sides.** The left and the right side get the same energy.
3. **Attacks.** The recorded attacks are added.
4. **Low notes.** Only for a bass, the notes below about 180 hertz are added as they were before the roughness, until 60 percent of the energy lies below 200 hertz.
5. **Level.** What lies below 30 hertz is lowered. The loudness becomes -16 LUFS (a unit of loudness that follows hearing), or less if the highest point of the wave would otherwise pass 87 percent of the possible range.

### Clear tones

The spectrum shows the energy at each frequency. A clear tone is a narrow peak in it. `judge` examines up to 36 places for 0.7 seconds each: 24 with the strongest hits, and the loudest ones of 12 equal stretches of the recording. The result is the middle value of the four clearest places. It adds up the energy of all lines that have more than 12 times the middle power of the lines around them, and divides it by the whole energy. Before this, the energy of each line is multiplied by its frequency, so that high tones and high noise count more. **Limitation:** a bell in strong hiss is therefore judged as unsuitable. For even noise, the chance that a line is so strong is about $2^{-12}$, or 1 in 4000. A tone must also be at the same frequency in both halves of the 0.7 seconds. This excludes gliding tones.

## In the code

- [`ession/instrument.py`](../ession/instrument.py) judges and plays.
- [`ession/resonance.py`](../ession/resonance.py) finds the modes.
