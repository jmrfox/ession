# 3. Notes, pitch and sequences

Previous: [Oscillators and envelopes](02-oscillators-and-envelopes.md) · [Index](README.md) · Next: [Euclidean rhythms](04-euclidean-rhythms.md)

## The idea

A `Note` is one event: a pitch, a duration and an amplitude (volume). A **rest** is a note that is silent. A `Sequence` plays a list of notes one after another at a chosen tempo. The rhythm and melody generators on the later pages all produce lists of `Note` objects, so this is the common language between them.

## Why a musician would use it

A sequence is the code version of a step sequencer (a device that plays a short loop of equal steps) or a piano roll (a chart in music software, with time from left to right and pitch from bottom to top). Because it is an ordinary Python list, you can reverse it, repeat part of it, or replace every fourth note, and then render it again at once.

## The mathematics of pitch

### From note names to frequencies

Pitch is heard in ratios: going up one **octave** always means doubling the frequency. **Equal temperament** divides the octave into 12 equal ratios, called **semitones**. If the ratio is $q$, then $q^{12} = 2$, so $q = 2^{1/12}$, about 1.0595.

MIDI (a standard for connecting musical instruments) numbers the semitones, with 69 for the A above middle C. The code sets that note, `"A4"`, to 440 Hz. A note with MIDI number $m$ then has the frequency

$$f(m) = 440 \cdot 2^{(m - 69)/12} \text{ Hz}.$$

A note name is a letter, an optional accidental, and an octave number $o$. The code computes

$$m = 12 (o + 1) + s,$$

where $s$ is the number of semitones above C: C is 0, D is 2, E is 4, F is 5, G is 7, A is 9 and B is 11. A sharp (`#`) adds 1 and a flat (`b`) subtracts 1. So `"C4"`, which is middle C, is $12 \cdot 5 + 0 = 60$. **Limitation:** double sharps and double flats are not understood, and some other programs number octaves differently, so their C3 can be this library's C4.

### Pitches between the semitones

A pitch can also be a number, which is taken as a frequency in hertz. This lets you leave equal temperament. An interval with frequency ratio $r$ is $1200 \log_2 r$ **cents** wide, where 100 cents make one semitone. For example, the pure fifth $3/2$ is about 702 cents, while the fifth of equal temperament is 700.

Two tones that are close in frequency produce **beats**, which are regular pulses in volume. From the identity

$$\sin(2 \pi f_1 t) + \sin(2 \pi f_2 t) = 2 \cos\left(2 \pi \frac{f_1 - f_2}{2} t\right) \sin\left(2 \pi \frac{f_1 + f_2}{2} t\right),$$

the volume rises and falls $\lvert f_1 - f_2 \rvert$ times per second. You can choose the difference so that the pulses fit your tempo, as in the example below.

## The mathematics of time

### Beats and seconds

At a tempo of $T$ beats per minute, one beat lasts $60/T$ seconds. A note of $d$ beats lasts $60 d / T$ seconds. When a beat is a quarter note, a sixteenth note is $d = 0.25$. With `use_seconds=True`, durations are taken as seconds and the tempo is ignored.

### Timing and loop length

A note can start only on a whole sample, but its exact time is usually between two samples. `Sequence.render` counts the beats from the start of the whole result and rounds each start to the nearest sample. Note $i$ (counting from 0) starts at sample

$$n_i = \mathrm{round}\left(\frac{60 f_s}{T} \sum_{j \lt i} d_j\right),$$

and lasts until note $i + 1$ starts. Every start is therefore at most half a sample from its exact time, and the errors never add up. Equal notes can differ in length by one sample. The length of the whole result is the exact length, rounded in the same way. This also holds with `render(repeat=30)`, because the repeats are counted as one long sequence.

**Limitation:** a file holds a whole number of samples, so if another program repeats the file, the rounding of its *total* length does add up, by at most half a sample per repeat. For example, 64 sixteenth notes at 130 beats per minute should last 325,661.54 samples and are written as 325,662. After 30 repeats in another program, that is 14 samples (0.3 milliseconds) late.

There is no rounding at all when a sixteenth note is a whole number of samples. At 44,100 samples per second, this is true for these whole-number tempos between 80 and 220:

> 84, 90, 98, 100, 105, 108, 125, 126, 135, 140, 147, 150, 175, 180, 189, 196, 210

Notably, 120 is not in the list (its sixteenth note is 5512.5 samples). For breakbeat, 140 and 175 are good choices, and for hard techno, 140 and 150.

`seq.duration_seconds` gives the exact length, not the rounded one.

## What the code does

- Notes follow each other without a gap and never overlap. For chords or layers, render several sequences and combine them with `Audio.mix`.
- The phase of the wave starts again at zero for every note, so two equal notes give equal samples, except that one of them can be a sample longer (see above).
- `Note(None)` and `Note(0)` are rests. `rest(2)` is a shorter way to write a rest of 2 beats. The function `parse_pitch` gives 0 for both.
- `render(repeat=4)` plays the list four times. A `repeat` of 0 or less plays it once.
- **Limitation:** a sequence plays tones made by an `Oscillator`. It cannot play clips from a recording. [Page 13](13-working-with-recordings.md) shows how to place clips on a beat grid.

## Example

This writes a four-bar piece: a bass riff over a drone (a long held tone). The drone is two sawtooth tones that are tuned slightly apart, so that they pulse exactly once per beat.

```python
from ession import Audio, Note, Oscillator, Sequence, note_to_freq, rest

TEMPO = 140
pitches = ["E2", "E2", None, "E2", "F2", "E2", None, "Bb2"] * 8
riff = [Note(p, 0.25) if p else rest(0.25) for p in pitches]
saw = Oscillator("sawtooth", attack=0.002, release=0.02)
bass = Sequence(riff, tempo=TEMPO, oscillator=saw).render()

beat_rate = TEMPO / 60  # beats per second
low = note_to_freq("E2")
drone_a = Sequence([Note(low, 16)], tempo=TEMPO, oscillator=saw).render()
drone_b = Sequence([Note(low + beat_rate, 16)], tempo=TEMPO, oscillator=saw).render()

print(len(bass), "samples;", 64 * 4725, "expected")  # 302400 both times
audio = Audio.mix(bass, drone_a, drone_b, levels=[1.0, 0.5, 0.5])
audio.normalize(0.9).write("audio/docs/03_bass.wav")
```

The pulse of the drone's second harmonic is twice as fast, that of the third is three times as fast, and so on. All of these are whole-number multiples of the beat, so the drone's movement stays locked to the riff.

## Harsh but organized

- Use few pitches. The riff above has three, and two of them (E to F, a semitone, and E to B flat, six semitones) are dissonant. Dissonance gives tension, and repetition gives order.
- Keep the note list fixed and change only the sound from bar to bar, for example by giving each bar an `Oscillator` with a different waveform.
- Beats between slightly detuned tones are a slow, regular movement. They are a way to make a drone rough without any randomness.

## References

This page uses no outside source. The equal-temperament formula and the name-to-number rule are the definitions in [`ession/pitch.py`](../ession/pitch.py), and the rest of the mathematics is derived above.
