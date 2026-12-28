# 18. Two recordings that act on each other

Previous: [The auto kit](17-auto-kit.md) · [Index](README.md) · Next: [Audacity projects](19-audacity-projects.md)

## The idea

The [loop lab](15-loop-lab.md) cuts one recording into pieces and puts them in a new order. This page is about two or more recordings that also change each other. Each recording is cut, ordered and treated with its own settings. Then up to four **interactions** connect them:

1. **Rhythm:** one recording plays its pieces at the times at which another one plays.
2. **Matching:** pieces of one recording are replaced by the most similar pieces of another.
3. **Loudness control:** the loudness of one recording lowers or raises the volume of another.
4. **Imprint:** the rhythm and tone colour of one recording shape the sound of another. [Page 20](20-imprinting.md) explains it.

In every interaction, one recording **leads** and another **follows**. The recordings have letters: A, B, and so on. The direction `ab` means that A leads and B follows, and `ab,ba` means both ways.

The result is one new **track** (a sound file of its own) for each recording, and the **mix**, which is the sum of the tracks (except with [Make room](#make-room-a-help-for-listening)). Everything that you hear comes from the recordings. No sound, rhythm or drum role is added.

```sh
uv run scripts/loop_lab.py --interact drums.wav machine.wav
```

In the browser, the same is on the second tab of [the loop lab page](16-loop-lab-page.md), for two recordings. The command line and Python accept two to eight.

## Why a musician would use it

If you play two loops at the same time, they only share a tempo. An interaction gives them a relation that a listener can hear: a metal spring plays the rhythm of a breakbeat, a drum loop is rebuilt from factory sounds, or a drone breathes with a kick drum. Rhythm and matching carry the idea of sampling further. Loudness control is known in music production as **sidechain compression** (when the follower is lowered) and as a **keyed gate** (when it is opened).

![B plays the rhythm of A, the volume that A gives to B, and the tracked beats of a player who speeds up](figures/two_recordings.png)

## Two tempos

The **source tempo** belongs to one recording, and a recording may have none. The **project tempo** is the one grid that all results share, and it always exists. It is, in this order: the tempo that you type; the source tempo of the first recording that has one; or 120 BPM (beats per minute). The page and the program say which of the three was used.

### Three kinds of timing

You choose the **timing** of each recording:

| Timing | Meaning | How it is cut on the beat grid | How it is placed in the project |
| --- | --- | --- | --- |
| steady | one exact tempo, such as a drum machine | exactly on a rigid grid | its rhythm is made faster or slower, to reach the project tempo |
| loose | beats that a person played, whose speed drifts | on beats that are found one by one | each beat is put on a beat of the project, or keeps some of its drift |
| none | no beat, such as a drone or a field recording | not possible, so it is cut at hits instead, and a note says so | each piece is put on the nearest sixteenth note, and the speed is not changed |

Without your choice, a tempo in the file name (such as `100-bpm`) or a typed tempo means steady. Otherwise the program uses its own judgement, which is only a suggestion.

### Is there a tempo at all?

A tempo can be computed from almost any set of hits, also from hits at random times. The program therefore asks how well the hits fit the grid of sixteenth notes. For the tempo $T$ and the hits at times $t_1, \dots, t_n$ in seconds, each hit becomes an angle, its place between two grid lines, and the **regularity** is the length of the average direction:

$$R = \left| \frac{1}{n} \sum_{k=1}^{n} e^{2 \pi i \, t_k T / 15} \right|.$$

$R$ is 1 if every hit has the same distance to its grid line, and near 0 if the distances are spread evenly. A few random hits also fit *some* tempo by accident. The program therefore makes 200 sets of as many random hits, finds the best tempo from 60 to 200 BPM for each, and takes the value that 99% of the sets stay below. The timing is judged steady if $R$ reaches this value and also 0.5. **Limitation:** I lowered the value 0.5 from 0.6 after a test with one real breakbeat, whose regularity is 0.58. It is a choice and not a law.

If the whole recording fails, parts of 5 seconds are judged alone. If at least half of them are regular, the suggestion is loose, because a drifting beat is regular for a short time. Otherwise it is none.

I tested this with synthetic hits that were up to about 10 milliseconds early or late, 100 sets for each number of hits. Of the regular sets, 92 were trusted with 6 hits, and all of them with 10, 20 and 40 hits. Of 400 random sets, 1 was trusted and 4 were called loose. **Limitation:** real music is harder. The hits must be found first, and in blurred recordings many are missed. A drum loop named "100 bpm" and an ambient loop named "80 bpm" were both judged to have no tempo. Their file names gave the right one, but without the names you would have to type it. **Limitation:** a trusted tempo can still be half or twice the one that you hear, because hits that fit one grid also fit the other.

### Following a loose beat

The beats of a loose recording are found with **dynamic programming**, a method that finds the best of all possible solutions by keeping the best partial solution for every moment. Let $s(t)$ say how strongly a sound starts at time $t$. The beats $b_1 < b_2 < \dots$ with the distances $g_j = b_{j+1} - b_j$ are chosen so that

$$\sum_j s(b_j) - \lambda \sum_j \left( \log_2 \frac{g_{j+1}}{g_j} \right)^2$$

is as large as possible. The first sum wants beats on strong hits, and the second wants the distance to change slowly. The distances may differ by 25% from the measured or typed tempo. A beat with a hit within 35 milliseconds then moves to that hit.

**Tightness** from 0 to 1 sets $\lambda = 10^{1 + 3 \cdot \text{tightness}}$. It also moves each beat towards the average of up to four neighbours on either side, which is where it would lie if the player had kept an even speed there. At 0 each beat is taken where it was played, and at 1 the speed changes only smoothly.

I tested 12 synthetic recordings that became 10 to 30% faster or slower. With the right average tempo typed in, all beats were found within 30 milliseconds. **Limitation:** without a typed tempo, the measured tempo was half the right one in 6 of the 12, all of them with an average above 120 BPM, and then only every second beat was found. Look at the beat lines on the page, and type the tempo if they are wrong. I had no real recording of a person playing, so this case is only tested with synthetic sounds.

### Enforcing the source tempo

These settings belong to each recording and need a tempo, except the last one:

- `cut.method=beats` cuts on the grid. `cut.division` is the distance of the lines in sixteenth notes: 16 is a bar, 4 a beat, 2 half a beat, and 1 a quarter of a beat.
- `cut.offset` moves the grid in milliseconds, for a recording whose first beat is not where the program thinks it is.
- `cut.snap` moves each cut from its line towards a nearby hit: 0 stays on the line and 1 goes to the hit. Only hits within `cut.snap_reach` milliseconds count.
- `cut.enforce` works in the opposite direction. The recording is cut in another way, for example at hits, and each cut then moves towards the nearest grid line.
- `order.even` decides how the pieces of a loose recording or of one without a tempo are placed. At 1 they lie on the grid of the project, and at 0 they keep their own timing. **Limitation:** at 1, if several pieces of a recording without a tempo fall on the same sixteenth note, only the loudest is played.

## The mathematics of rhythm

Let the leader's events start at the times $t_1, \dots, t_n$ with the strengths $\ell_1, \dots, \ell_n$. The **strength** is the level in decibels of the loudest 50 milliseconds of the piece, compared with the loudest piece of its recording.

The follower plays at $\mathrm{round}(n \cdot \text{share})$ of these times. It takes the loudest first, or a random choice. With the same seed, a larger **share** only adds events. By default the follower's pieces come in the follower's own order, one after the other. With `rhythm.choose=moment`, it plays the piece that it would have played at that moment.

If $m$ is the strength of the follower's piece, its volume changes by

$$\text{follow} \cdot (\ell_k - m) \text{ decibels.}$$

With **follow** 0, the follower keeps its own loudness, and with 1 it copies the accents of the leader. **Own** keeps a share of the follower's own events as well.

If the direction is `ab,ba`, both recordings use the *original* rhythm of the other, so they exchange rhythms. **Limitation:** a long piece can still ring when the next one starts. Set `b.treat.fit=cut` to stop each piece when the next begins.

## The mathematics of matching

Each piece $i$ has four properties: the tone colour $c_i$ (the level in 24 frequency bands in units of 10 decibels, relative to its strongest band), the loudness $l_i$ (in units of 10 decibels), the length $d_i$ (as a logarithm to base 2) and the pitch $p_i$ (in units of 6 semitones). The difference between piece $i$ of the leader and piece $j$ of the follower is

$$D_{ij} = \sqrt{w_c \lVert c_i - c_j \rVert^2 + w_l (l_i - l_j)^2 + w_d (d_i - d_j)^2 + w_p \min(|p_i - p_j|, 2)^2}.$$

The **weights** $w$ from 0 to 1 say how much each property counts. The pitch weight is 0 at first, because many sounds have no clear pitch. If it is raised, a follower's piece without a clear pitch counts as 2 units away, and if the leader's piece has none, pitch is left out for that piece.

The pieces of the follower are sorted by $D_{ij}$, and the one at rank $r$ is chosen with a weight of $(1 - \text{similarity})^r$, as on [page 15](15-loop-lab.md#how-similar-two-pieces-are). Further controls are:

- **Share:** the chance that a piece is replaced. A larger share only adds replacements.
- **Repeat limit:** how often one piece may be used before all others had their turn. It prevents one piece from replacing everything.
- **Relative:** two recordings can differ so much that all pieces are most similar to the same few. At 1, the average of each recording is first subtracted from its pieces. The brightest piece of a dark recording then finds the brightest piece of the other.
- **Follow:** at 1, the new piece gets the loudness of the piece that it replaces.

The replaced pieces play in the *leader's* track, because they rebuild the leader. **Limitation:** "most similar" means the smallest $D_{ij}$, and not that the two sound alike. If the follower has no short dark sound, a kick drum gets the least bad replacement.

## The mathematics of loudness control

The leader's finished track is first limited to a **band** of frequencies, for example 20 to 150 hertz, so that only the kick drum counts. Its level $L(t)$, in decibels relative to its loudest moment, gives the wanted amount of control from 0 to 1:

$$a(t) = \mathrm{clip}\left(1 + \frac{L(t)}{\text{range}},\ 0,\ 1\right).$$

With a **range** of 24 decibels, control starts when the leader is 24 decibels below its loudest moment and is complete at that moment. The real amount $y$ moves towards $a$ with two speeds. In one millisecond,

$$y \leftarrow y + \left(1 - e^{-1/\tau}\right) (a - y),$$

where $\tau$ is the **attack** time in milliseconds if the amount rises, and the **release** time if it falls. After the time $\tau$, about 63% of the way is done. The follower's volume changes by $-\text{depth} \cdot y$ decibels (**duck**, the follower makes room) or $-\text{depth} \cdot (1 - y)$ decibels (**open**, the follower is heard only with the leader).

The loop has no beginning for this calculation: it is repeated until the amount at its end leads into the amount at its start. The volume therefore does not jump when the loop repeats. **Limitation:** the control reacts to the leader and cannot look ahead, so with a long attack the start of a hit is not yet lowered. Tracks are controlled by the sound of the leader *before* it is controlled itself, so `ab,ba` has no feedback.

## Audible, less crowded, softer or harsher

A sound can be impossible to hear although it is loud on its own, because a louder sound has similar frequencies at the same moment. This is called **masking**. Making two recordings equally loud does not prevent it. This section explains how the program measures it, and which settings help. All of these settings are off at first. Make room only changes the mix that you listen to. The settings for hits and harshness change the sound of a track itself, so they are also in its file.

### How audible is each track?

Every variation says how audible each track is, for example "A clearly audible (58%), B practically inaudible (8%)". The percentage is the share of a track's loudness that is left when the other tracks play too. It comes from a simple model of hearing. The sound is divided into 36 frequency bands and into frames of 43 milliseconds, 10 milliseconds apart. For the energy $E$ of the track, the masking $M$ of the other tracks and the quietest audible energy $Q$ in one band and frame, the loudness alone and in the mix is

$$N_{\text{alone}} = (E + Q)^{0.23} - Q^{0.23}, \qquad N_{\text{mix}} = (E + M + Q)^{0.23} - (M + Q)^{0.23}.$$

The audibility is the sum of $N_{\text{mix}}$ over all bands and frames, divided by the sum of $N_{\text{alone}}$. The masking $M$ is the energy of the other tracks, spread to neighbouring frequencies and to the time just after a sound.

| Audibility | Words |
| --- | --- |
| below 9.5% | practically inaudible (a warning also appears) |
| 9.5 to 16% | faint |
| 16 to 30% | audible |
| 30% and more | clearly audible |

I chose these limits after one person had rated 24 mixes of real recordings. In the three mixes of two or three recordings in which that person could not hear a layer, or in which one sound took all the room, the weakest track had 8 to 11%. In the four mixes of two recordings that the person loved, it had at least 16%. **Limitation:** this is one person and few mixes. The model is rough: it ignores that the ear also separates sounds by direction, pitch and rhythm. In two loved mixes of three recordings, a quiet background track had only 10%.

### Make room: a help for listening

If a track is covered, `room` from 0 to 1 lets you hear it in the mix, so that you can judge the combination without setting volumes. **It only changes the mix that is played. The files of the separate tracks and the Audacity project are exactly the same as without it.** While it is on, the tracks therefore do not add up to the mix. You set the final volumes yourself in Audacity.

With $n$ tracks, every track should reach an audibility of $0.6 \cdot \text{room} / n$ in the mix, so 15% for two tracks at 0.5. Tracks that already reach this are not raised. If all of them do, the mix does not change either. A track below the goal is helped only until it reaches it, by three means together:

- A fixed filter raises it by up to 6 decibels at the frequencies that matter for it and that the others cover least.
- The whole track becomes louder by up to 6 decibels.
- The other tracks become quieter by up to 9 decibels, only at the moments and frequencies at which they cover it. Their attacks and everything below 150 hertz are never reduced, so drums keep their weight.

I compared the three on eight mixes. The filter gave the same audibility as a plain rise in level and covered the drums less. Reducing the other tracks alone was too weak. **Limitation:** because of these limits, the goal is not always reached.

### Fewer and shorter hits

Two settings of each recording make a track less crowded. They also work in the loop lab for one recording.

- `order.thin` leaves out this share of the hits, the weakest first. Of equally strong hits, those on the beat stay longest. The hits are left out at the very end, so the rhythm that another recording takes from this one does not change.
- `treat.choke` shortens a piece when the next one of the same track starts. At 0 it rings on, and at 1 it stops within 5 milliseconds. Let $r$ be the part of the piece that would still ring, and $c$ the setting. The rest then fades out over $r (1 - c) / c$, which is the whole rest at 0.5 and a third of it at 0.75. **Limitation:** a quiet hit also shortens a loud one before it.

### Harshness of each recording

`treat.harshness` from −1 (softest) to 1 (harshest) changes a whole track. The loudness of the track stays the same (measured in **LUFS**, a unit that follows hearing), so you compare the colour and not the volume. **Limitation:** the highest peak of the whole set is set to −1 decibel afterwards. This can change the volume of all tracks together, but not their balance.

- **Above 0**, the range around 3,000 hertz, where the ear is most sensitive, is raised by up to 12 decibels. Half of the sound above 200 hertz is then **saturated**: its peaks are flattened with the curve $\tanh$, which adds overtones. The bass stays clean.
- **Below 0**, the range from 2,000 to 9,000 hertz is lowered, by up to 4 decibels always and by up to 12 at its loudest moments. **Limitation:** this makes a distorted sound milder, but it cannot undo distortion that is already in the recording.

The effect `distortion` works on single pieces and at random. Harshness works on the finished track.

## Sound that is too low to be heard

Some recordings contain strong movements below about 20 hertz, or a constant **offset** (the wave does not swing around 0). Nobody hears them, but they use up the volume and mislead every measurement of loudness and tone colour. In one industrial loop, 89% of the energy was of this kind. Equal loudness and matching then compared something inaudible.

This low energy is therefore removed from every recording when it is loaded, before it is cut or measured. This step cannot be switched off. Loops that were made with earlier versions of the program did not have it. A filter lowers 20 hertz by 3 decibels, and everything below by 12 decibels more for each octave. At 30 hertz the loss is 0.8 decibels, and at 40 hertz it is 0.3. If the end of a recording runs into its start without a jump, the filter treats it as a loop. Otherwise it assumes silence before the start, so that a cut-off bass at the end does not leave a trace at the start. If at least a tenth of the energy was removed, a note says so. **Limitation:** results from before this step was added cannot always be repeated. In my test with 24 older mixes, the cutting often found a few more or fewer pieces, so the random choices then took other pieces. With `levels=equal`, the balance also changed by up to 5 decibels.

## Order of the steps, levels and length

The steps always run in this order: low energy is removed; each recording is cut and ordered; rhythm; matching; weak hits are left out; the pieces are treated, shortened and placed; harshness; imprint; loudness control; the volume of each track. Make room comes last and only affects the mix that is played. The harshness of an imprinted track comes after its imprint, because an imprint would even it out again.

All recordings are converted to one sample rate (the highest, unless you choose one). Every file has exactly $16 B S$ samples, for $B$ bars and a sixteenth note of $S$ samples, as on [page 15](15-loop-lab.md#the-mathematics-of-an-exact-loop). What runs past the end is added at the start. A piece that is longer than the whole loop, such as a drone without hits, stops after one loop, so that it is not laid over itself.

One single number then multiplies *all* tracks of *all* variations of a set, so that the highest peak of any track or sum of tracks is −1 decibel. This has three results. The balance between the recordings stays as it was, the tracks add up to the mix exactly (without Make room), and two variations can be compared without a hidden change of loudness. Use `levels=equal` if one recording is far too quiet, and `a.volume` or `b.volume` to set the balance by hand. **Limitation:** the peak is that of the samples. Between two samples the real wave can be slightly higher.

## Many variations to compare

`compare` decides what differs between the variations:

- `chance`: only the random choices.
- `interactions`: every combination of the interactions that are switched on. Three interactions give eight variations, from none to all, and four give sixteen.
- `sweep`: one control in equal steps, such as `rhythm.share` from 0 to 1. A control with named options goes through its options. Everything else, also the random numbers, stays the same, so that you hear only this control.

| Preset | What it does |
| --- | --- |
| `all` | uses rhythm, matching and loudness control together |
| `rhythm` | B plays the rhythm of A |
| `rebuild` | every piece of A is replaced by one of B |
| `duck` | A pushes B down |
| `open` | A opens B |
| `exchange` | A and B exchange their rhythms |
| `imprint-tone` and four others | A shapes the sound of B ([page 20](20-imprinting.md)) |

## Example

```python
import numpy as np

from ession import Audio
from ession.looplab import cut, prepare
from ession.looplab.interaction import InteractionSettings, apply_preset, make_interactions
from ession.looplab.interaction_output import write_interactions

# A: a synthetic drum loop. Replace it with your own recording.
rate = 44100
t = np.arange(rate // 2) / rate
kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.08)
snare = np.random.default_rng(1).normal(0, 0.3, len(t)) * np.exp(-t / 0.05)
drums = Audio(np.concatenate([kick, snare, kick, snare] * 2), rate)
melody = Audio.read("audio/example_1.wav")  # B: a plain melody

a = prepare(drums, "drums", tempo=120)
b = prepare(melody, "melody", timing="none")
settings = InteractionSettings(bars=2, compare="sweep", sweep="rhythm.share",
                               sweep_from=0.25, variations=3)
apply_preset(settings, "rhythm")
settings.set("control.on", True)
settings.set("control.depth", 6)

sets = [cut(a, settings.recordings[0].cut), cut(b, settings.recordings[1].cut)]
made = make_interactions(sets, settings)
for m in made:
    print(m.description, [len(track) for track in m.tracks])
write_interactions(made, "audio/docs/18_two", sets, settings)
```

The same kind of result on the command line, with a sweep of the depth:

```sh
uv run scripts/loop_lab.py --interact drums.wav drone.flac --preset open --timing-of B=none --part-of B=10:30 --sweep control.depth 0 48 --variations 4
```

With fewer weak drum hits, a softer drum sound, and room for the covered track while you listen:

```sh
uv run scripts/loop_lab.py --interact drums.wav machine.wav --set room=0.5 --set a.order.thin=0.2 --set a.treat.harshness=-0.5
```

`--set NAME=VALUE` changes any setting. A name that starts with a letter and a full stop, such as `b.order.method`, belongs to that recording. `--interact --list-settings` prints all names.

## What the code does

- `tempo.py` judges and tracks tempos, `interaction.py` holds the first three interactions, `imprinting.py` the fourth, and `interaction_output.py` writes the files.
- Each variation gives `v01_mix.wav`, `v01_A_<name>.wav`, `v01_B_<name>.wav` and so on. `loops.json` lists the files, the project tempo, every setting and every event, and `index.html` plays the files. The `artist` and `comment` tags of every file name *all* sources, because a track of A can contain pieces of B. **Limitation:** the program copies the credits and does not check the licences. If one source forbids commercial use, so does the result.
- To mix a variation in Audacity, write a project file: `uv run scripts/loop_lab.py --audacity audio/loops/drums_bass --choose 2` ([page 19](19-audacity-projects.md)). To import the files yourself instead, set the project to the **exact tempo** that is shown, and import the tracks at time zero. The mix is only for listening, so do not import it as well.
- `mixing.py` holds the model of hearing, make room, harshness and the measurement of loudness. The audibility of every track is also in `loops.json`.
- Adding a recording does not change the random choices of the others.
- **Limitation:** every bar has four beats, and pitches and keys of the recordings are not adjusted to each other.

## Structure

- **Start with every combination** (`compare=interactions`). It shows which interaction does something useful for your two recordings.
- **Then sweep one control** of the interaction that you like, and keep the best value.
- **Let one recording stay simple.** If A keeps its original order, a listener recognizes its rhythm when B plays it.
- **Use the tracks as sections.** Play A alone, then the new B alone, then both.

## References

- N. I. Fisher, *Statistical Analysis of Circular Data*, Cambridge University Press (1993), for the average direction of angles.
- B. R. Glasberg and B. C. J. Moore, "Derivation of auditory filter shapes from notched-noise data", *Hearing Research* 47 (1990), 103–138, for the widths of the frequency bands.
- E. Terhardt, "Calculating virtual pitch", *Hearing Research* 1 (1979), 155–182, for the quietest audible level.
- Recommendation ITU-R BS.1770 for loudness in LUFS.
- D. P. W. Ellis, "Beat tracking by dynamic programming", *Journal of New Music Research* 36 (2007), 51–60, for the idea of the beat tracker. The code here differs: it keeps a score for every distance, so that the tempo can drift.

I checked the details of the works by Fisher and Ellis against the Crossref catalogue. The other three are given from memory, and only the loudness was tested against a value that the recommendation states. I did not read them again for this page. The formulas describe the code in [`ession/looplab`](../ession/looplab), and the tests check them with synthetic sounds. One person has rated 24 mixes by listening. Those ratings came before the settings for audibility, crowding and harshness were built, and nobody has judged these by listening yet.
