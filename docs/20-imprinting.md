# 20. Imprinting one sound on another

Previous: [Audacity projects](19-audacity-projects.md) · [Index](README.md) · Next: [Song kits](21-song-kits.md)

## The idea

[Two recordings](18-two-recordings.md) can share a rhythm, exchange pieces or control each other's loudness. In all of these, every piece still sounds as it was recorded. An **imprint** goes further and changes the sound itself: an alarm speaks with the tone colour of a breakbeat, or a drum loop is built only from the sounds of springs.

The **tone colour** of a sound at one moment is the broad outline of how strong its low, middle and high frequencies are. The **leader** gives the movement, which is its rhythm and its changing tone colour. The **follower** gives the sound that is heard. In the direction `ab`, A leads and B follows.

```sh
uv run scripts/loop_lab.py --interact drums.wav alarm.wav --preset imprint-tone
```

In the browser, the imprint is the fourth box under *How they act on each other*, on the second tab of [the loop lab page](16-loop-lab-page.md).

![The leader, the follower and the imprint as pictures of their frequencies over time](figures/imprinting.png)

## Why a musician would use it

If a drum loop only changes the volume of a drone, you hear a drone that becomes louder and quieter. In an imprint, a kick drum opens the low frequencies and a snare drum the high ones, so that the drone itself seems to be drummed. The two sounds become one. Electronic musicians know the best-known tool for this as a **vocoder**, which is mostly used to let a synthesizer speak with a human voice.

## The five methods

| Method | Preset | What it does | Try as B, the follower |
| --- | --- | --- | --- |
| `tone` | `imprint-tone` | the follower gets the tone colour of the leader at every moment | an alarm, a machine, a drone |
| `bands` | `imprint-bands` | the loudness of each frequency band of the leader controls a band of the follower | scraping, noise, voices |
| `hits` | `imprint-hits` | every hit of the leader rings through a strong sound of the follower | metal, springs, a room |
| `moments` | `imprint-moments` | the leader is rebuilt from short moments of the follower | a long recording with many different sounds |
| `shared` | `imprint-shared` | only the frequencies that both contain at the same moment remain | a sound that is as rich as the leader |

The presets work with any recordings. They come from a trial in which the person for whom this program was made liked the results of these five methods best. I compared the presets with the liked sounds by measurement, given the same drum loops. The balance of low and high frequencies is close to that of the liked sounds in all five. Differences that remain come mainly from the passage of the follower, which the program chooses itself. **Limitation:** this is the judgement of one listener about a few recordings.

## What happens to the tracks

- The imprint becomes the new track of the **follower**. It gets the typical level of the leader, because it takes over the leader's part.
- The leader's own track is **muted**, so that only the imprint is heard. `imprint.keep=yes` also keeps it. The file of a muted track exists and is silent.
- The mix is still the exact sum of the tracks, so an [Audacity project](19-audacity-projects.md) sounds the same. The one exception is [Make room](18-two-recordings.md#make-room-a-help-for-listening), which changes only the mix that is played. A muted track counts neither there nor in the report of how audible each track is.
- With `ab,ba`, both recordings lead and follow, so none is muted. Both imprints use the tracks as they were *before*, so there is no feedback. If one follower has several leaders, such as `ac,bc`, the leaders are added up first.
- No limiter is used, and distortion only if you raise the harshness of a recording. Like all variations, imprints are only made louder or quieter as a whole.

### The sound of the follower

`imprint.sound` decides what is shaped:

- `track` is the follower's finished track, with its order and its effects. Rhythm and matching can then be heard through the imprint. Where this track is silent, the imprint is silent too.
- `passage` is a continuous passage of the recording, repeated without a gap. It is best for alarms, machines and drones, and the presets use it. **Limitation:** the order of the pieces, the rhythm and the matching of the follower cannot be heard then. A warning says so if you combine them.

By default the program finds a passage that is loud and has few pauses. It compares blocks of 50 milliseconds, counts everything 30 decibels below the loudest block as a pause, and takes the place with the highest average level in decibels. To choose it yourself, set `imprint.find=no`, `imprint.position` from 0 (the start of the recording) to 1 (its end) and `imprint.length` in seconds. Excluded pieces are left out. A passage that is more than 80 decibels below the whole recording counts as silent, and a warning says so. The method `hits` then uses the last piece with sound before that place. **Limitation:** the passage keeps its own speed. If it has a rhythm, that rhythm does not fit the project tempo.

### Harshness and fewer hits

The settings of each recording from [page 18](18-two-recordings.md#audible-less-crowded-softer-or-harsher) also work with an imprint:

- **Harshness of the leader** changes the leader's track before the imprint, so the imprint takes on some of it. **Harshness of the follower** changes the finished imprint. Before the imprint it would mostly be evened out again.
- **Leaving out weak hits** of the leader leaves them out of the imprint too.
- **Stopping a piece when the next one starts** shortens the pieces in the track of a recording. With the method `hits`, this setting of the follower stops what rings on when the next hit starts.
- **Limitation:** a `passage` has no separate hits. Leaving out hits of the follower then has no effect, and stopping its pieces has one only with `hits`. A warning says so.

## The mathematics

A **short-time spectrum** cuts a sound into short overlapping **frames** and gives the strength and phase (the position within the wave) of each frequency $f$ in each frame $t$. Let $C(t, f)$ be the short-time spectrum of the follower, $M(t, f)$ that of the leader, and $Y(t, f)$ the result.

### Tone colour

The logarithm of the strengths in one frame is itself a curve over frequency. A Fourier transform splits this curve into slow and fast ripples. Keeping only the slowest `detail` ripples gives the outline $E$, which is called the **spectral envelope**. This use of a transform of a logarithm is called a **cepstrum**. Then

$$Y = C \cdot \frac{E_M}{E_C^{\,e}},$$

where $e$ is **even out**. At 1, the follower's own outline is removed completely before it gets that of the leader. Its single tones, its noise and its phases stay. Frames last 46 milliseconds.

### Many bands

Both sounds are split into $K$ frequency bands with centres at equal distances in pitch, from 60 to 12,000 hertz. Let $m_k(t)$ be the loudness of band $k$ of the leader, smoothed over `smoothing` milliseconds, and $c_k(t)$ that of the follower, smoothed over 20 milliseconds. With $x_k(t)$ as band $k$ of the follower and $s$ as **shift**,

$$y(t) = \sum_k x_k(t) \cdot \frac{m_{k-s}(t)}{c_k(t)^{\,e}}.$$

With a shift of 6, each band of the leader opens the follower's band six places higher. **Limitation:** the lowest $s$ bands then get no sound.

### Thrown in

If a short click is played in a room, the room answers with an echo $h(t)$. **Convolution** lets every single sample of a sound start its own copy of this echo. Here each hit $x_i$ of the leader gets one of the eight loudest strikes $h_j$ of the follower, in turn:

$$y(t) = \sum_i (x_i * h_{j(i)})(t).$$

If the follower's track is used, a strike is one of its pieces. If a passage is used, a strike rings on as it was recorded, also over the next hit, and strikes start at least 0.25 seconds apart. It stops where an excluded piece begins. The strike fades by 60 decibels, which is to one thousandth, in `decay` seconds. Convolution multiplies the two spectra, and most sounds are strongest in the bass, so the result would be dull. **Even out** therefore flattens the strikes completely at 1, and the leader half as much.

### Rebuilt from moments

Let $V$ be the table of the strengths $|M(t, f)|$, and $W$ the same table for the follower, where every column is one moment of its recording. The program looks for amounts $H \ge 0$ with

$$V \approx W H.$$

This is **non-negative matrix factorization** with a fixed $W$. It starts with random amounts, and 20 rounds of the update

$$H \leftarrow H \odot \frac{W^\top (V / WH)}{W^\top 1}$$

bring $WH$ closer to $V$ ($\odot$ and the fractions act on each number separately). In between, only about `together` moments per frame are kept strong, and moments that follow each other in both sounds are favoured, so that the follower stays recognisable. The method is that of Driedger, Prätzlich and Müller. At most 60 seconds of the follower are searched. After 4 rounds the search goes on with the 1500 moments that are used most. In a test with two drum loops this halved the time and came equally close to the target. **Even out** acts on the leader here.

### Shared frequencies

With strengths between 0 and 1 and the **weight of the leader** $b$,

$$|Y| = \left( |C|^{1-b} \cdot |M|^{b} \right)^{1.2}.$$

A product is large only if both factors are, so a frequency that one sound lacks disappears. The follower gives the phases. Frames last 60 milliseconds.

### What is missing

An imprint can only use frequencies that the follower has. A drone of a few tones has no bass and no sharp attacks, however it is shaped. The person who tested the trial called one such result "thin" and another "very filtered". Measured in frequency bands, the first was 9 to 24 decibels weaker than its leader everywhere above 1250 hertz, and the second was 18 to 43 decibels weaker below 160 hertz.

**Add what is missing** (`imprint.fill`) compares the average strength of 24 bands of the imprint with those of the leader. Where the imprint is weaker, that band of the leader is added, up to the full gap at 1. It is 0 by default, because a pure imprint without the original drums is a good layer in a larger mix, and a layer does not need every frequency.

## Where the imprint stands in the order of the steps

The order is: cutting and ordering; rhythm; matching; placing the pieces; harshness; **imprint** (then the harshness of the follower); loudness control; the volume of each track. I chose it by measurement:

- **After ordering.** With the leader's pieces in a new random order, the loudness of an imprint made afterwards matched the leader with a correlation of 0.91 (1 is a perfect match). An imprint of the recording in its old order matched with only 0.24.
- **Before loudness control.** I lowered the follower by 24 decibels in half of the loop. If this came before the imprint, 0.3 decibels of it were left with `tone`, 2.4 with `bands` and 14.4 with `shared`, because the imprint evens out the follower. If it came after, all 24 were left.

A muted leader still controls the loudness of other tracks.

## Example

```python
import numpy as np

from ession import Audio
from ession.looplab import cut, prepare
from ession.looplab.interaction import InteractionSettings, apply_preset, make_interactions
from ession.looplab.interaction_output import write_interactions

# A: a synthetic drum loop. B: a humming machine. Replace both with your own recordings.
rate = 44100
t = np.arange(rate // 2) / rate
noise = np.random.default_rng(1)
kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.08)
snare = noise.normal(0, 0.3, len(t)) * np.exp(-t / 0.05)
drums = Audio(np.concatenate([kick, snare, kick, snare] * 2), rate)
long = np.arange(6 * rate) / rate
hum = sum(np.sin(2 * np.pi * f * long) for f in (110, 233, 415, 987)) * 0.1
machine = Audio(hum + noise.normal(0, 0.03, len(long)), rate)

settings = InteractionSettings(bars=2)
apply_preset(settings, "imprint-tone")
settings.compare, settings.sweep, settings.variations = "sweep", "imprint.fill", 3
settings.set("imprint.keep", True)  # also hear the drums in a track of their own

a = prepare(drums, "drums", tempo=120)
b = prepare(machine, "machine", timing="none")
sets = [cut(a, settings.recordings[0].cut), cut(b, settings.recordings[1].cut)]
made = make_interactions(sets, settings)
for m in made:
    print(m.description)
write_interactions(made, "audio/docs/20_imprint", sets, settings)
```

`imprint.method` can also change in steps. The variations then use the five methods one after the other, with everything else equal:

```sh
uv run scripts/loop_lab.py --interact drums.wav alarm.wav --preset imprint-tone --sweep imprint.method 0 1
```

The functions in `ession.imprint` work without the loop lab. They take two loops of the same length, which `ession.circular.as_loop` makes from any recordings.

## What the code does

- [`ession/imprint.py`](../ession/imprint.py) holds the five methods, [`ession/circular.py`](../ession/circular.py) the tools that treat a loop as a circle, and [`ession/looplab/imprinting.py`](../ession/looplab/imprinting.py) the settings, the presets and the passages.
- A window that reaches over the end of the loop reads on from its start, so an imprint repeats without a click.
- Sound that is too low to be heard is removed from every recording when it is loaded ([page 18](18-two-recordings.md#sound-that-is-too-low-to-be-heard)). The methods can create some of it again, so the same filter is also used once on the finished imprint.
- Analyses and finished imprints are kept while a set of variations is made. If you change only the amount or the volume in steps, the imprint is computed once.

Computing times on one desktop computer, for real recordings and without the time for cutting them:

| Method | Length of the loop | First imprint | Each further one with another setting |
| --- | --- | --- | --- |
| `tone` | 24 seconds | 2.6 seconds | 1.0 |
| `bands` (40) | 24 seconds | 4.2 seconds | 2.3 |
| `hits` | 24 seconds | 2.6 seconds | 2.8 |
| `moments`, from 60 seconds of sound | 14 seconds | 7.1 seconds | 4.6 |
| `shared` | 14 seconds | 2.7 seconds | 1.3 |

**Limitation:** these are single measurements. They were several times longer while other programs used the computer.

## Structure

- **Layer it.** Put a pure imprint over or under other tracks. It does not have to fill all frequencies.
- **Reveal the leader.** Begin with the imprint alone and bring in the original drums later. The listener already knows their rhythm.
- **Move one control over a piece.** Make a sweep of `imprint.amount` or `imprint.shift` and put the variations one after the other. The sound then slowly turns into something else while its rhythm stays.
- **Change the follower and keep the leader.** The same rhythm in alarm, springs and drone gives three related sections.

## References

- J. Driedger, T. Prätzlich and M. Müller, "Let it Bee: towards NMF-inspired audio mosaicing", *Proceedings of ISMIR* (2015), 350–356, for rebuilding from moments.
- D. D. Lee and H. S. Seung, "Learning the parts of objects by non-negative matrix factorization", *Nature* 401 (1999), 788–791, for the update of the amounts.
- H. Dudley, "Remaking speech", *Journal of the Acoustical Society of America* 11 (1939), 169–177, for the vocoder.

I checked the details of the last two works against the Crossref catalogue, and those of the first with a web search. I did not read the works again for this page. The formulas describe the code, and the tests check it with synthetic sounds.
