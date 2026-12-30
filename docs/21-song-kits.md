# 21. Song kits

Previous: [Imprinting](20-imprinting.md) · [Index](README.md) · Next: [Instruments](22-instruments.md)

## The idea

A **song kit** is one Audacity project with many different sounds, made from a folder of your own recordings. You choose the folder and press one button. Then you open the project, and build a song from what you like. You do not have to tune anything, because ession makes more sounds than it needs, drops the bad ones and keeps a varied set.

All sounds have one tempo and one sample rate. Every track starts at time 0 and lasts a whole number of bars, so you can move it, copy it and put tracks on top of each other at once. Loops repeat without a gap. Every sound is made from your recordings. In one group, **Instrument**, the tones are calculated from tones that were measured in a recording (see below). You can leave this group out.

## Making one

**On the page:** run `uv run scripts/loop_lab_gui.py`, open the tab **Song kit**, type a folder or drop files, and press **Make the project**.

**With a command:**

```sh
uv run scripts/song_kit.py my_sounds
```

The project goes into `audio/kits/my_sounds/`. ession does not start Audacity. You open the file yourself. An earlier project is never replaced: a new one gets a number at the end of its name.

**The first run takes about a minute longer.** The package librosa, which measures the recordings, then translates some of its functions into fast machine code and stores it for later runs. ession lets one process do this alone, because several processes at once can damage the stored files. If they are damaged anyway, ession notices it, empties them and fills them again. If that does not help, it stops and shows the command that installs the packages again.

ession reads WAV, FLAC, MP3, M4A, OGG and AIFF files, and some others. It takes the files directly in the folder, not those in folders inside it. A file that cannot be read is named and skipped. Programs that write `.m4a` files add a short silence at the start. ession removes it if the file states how long it is. **Limitation:** if a file does not state it, the silence stays, and the sound starts a few hundredths of a second late.

The result depends on a **seed**, the number from which all random choices start. The same files, settings and seed give the same set. Another seed gives another set:

```sh
uv run scripts/song_kit.py my_sounds --seed 2
```

## The controls

| Option | Meaning |
| --- | --- |
| `--sounds 40` | How many sounds, up to 120. Automatic gives 40 for up to 13 files, 52 for 20, and never more than 60. The group **Instrument** adds about one ninth to this. If the total would then be above 60, the other groups get fewer sounds: at most 54, together with 6 instruments. If you type a number, it includes the instruments. |
| `--tempo 140` | The project tempo in beats per minute (BPM). Automatic takes the tempo of the rhythmic recording that is nearest to the others, and prefers to slow the others down. A loop of 80 BPM also fits a project with 160, so the result can be twice or half of what you expect. |
| `--bars 4` | The usual length of a loop: 1, 2, 4, 8 or 16 bars of four beats. Usual is 8. Single hits and fills are shorter, and sounds that break up or turn into another one last at least 8 bars. |
| `--wild 0.8` | From 0 (close to the recordings) to 1 (strongly changed). |
| `--structure breakbeat` | Marks a file whose rhythm is kept (see below). A part of the file name is enough. Repeat the option for more files. |
| `--groups drums,bass` | Only some groups of sounds (see below). |
| `--versions 4` | How many sounds also get a calm and an intense version (see below). Automatic is one in five sounds, and at most 8. `0` makes none. |
| `--stems` | Also writes every track as a WAV file. |
| `--listen` | Only describes the files. |
| `--kind "file.wav=tonal"` | Corrects the kind of a file: `loop`, `hit`, `tonal`, `texture` or `changing`. |

## The change halfway

A loop of 8 bars holds 4 bars and their repetition with one small change, so that it does not tire the ear. With `--bars 4` each half has 2 bars, and shorter loops have no change. The seed chooses between these changes, and the list beside the project names the one of each sound under `halfway`:

- **fill:** the end of the last bar becomes a short run of strong places of the loop.
- **thin:** some weak hits are left out, sometimes in the first half, so that they come in halfway. No loud sound is removed with them, and no silence lasts longer than three beats.
- **exchange:** one or two pairs of pieces change places.
- **filter:** the high or the low part of the sound goes away and returns. No strong moment becomes more than 10 decibels quieter.
- **harshness:** the sound becomes harsher and returns.
- **gap:** silence of up to one beat before the loop starts again.

The change is measured: the usual difference between the two halves must lie between 1 and 4 decibels, compared in 24 frequency bands for every sixteenth note. Different loops of one kit usually differ by about 10. If a change is too weak or too strong, ession tries another strength and then another change. A sound for which nothing fits is dropped. **Limitation:** these limits are numbers and not the judgement of an ear, so a change can seem too weak or too strong to you.

## Calm and intense versions

A song needs quiet and full parts. Up to eight rhythmic sounds of a kit therefore get two more tracks: a **calm** version with fewer hits and a softer tone, and an **intense** version with more hits and a harsher tone. The three tracks stand next to each other and have the same number, for example *Drums 03 calm …*, *Drums 03 …* and *Drums 03 intense …*. They have the same length and rhythm. You can cut at any bar line and go on with any of the three without a click.

- **They come on top.** The versions do not count in `--sounds` or in the limit of 60. All other tracks are exactly the same with and without them.
- **Which sounds.** Loops with a clear rhythm from the groups *Drums*, *Perc*, *Bass*, *Imprint* and *Instrument*, spread over the groups and the recordings. Pairs are left out, because their two tracks belong together.
- **Calm.** Whole hits are left out, at the same places of every bar where possible, and the weakest places go first. The first beat and the strongest other place of the bar stay. A loud hit, which is less than 4 decibels below the loudest one, only goes if its place is left out in all bars, so that no single bar gets a gap. No bar becomes empty. What rang before such a hit fades on until the next one. The high part of the sound becomes weaker, and the track is about 2 decibels quieter. **Limitation:** other sounds that start together with a hit disappear with it, because the finished sound is one recording.
- **Intense.** One hit of the sound itself also plays at free places between the others, at the same places in every bar. The sound becomes harsher and about 1.5 decibels louder. The added hits are 6 decibels weaker than the strong ones, so the accents stay. Places where the sound itself would cover most of the added hits are not used.
- **Structural recordings.** If hits of such a recording are heard, the remaining ones keep their order and their times, and the calm version leaves out no loud hit. The intense version then adds no hits and only changes the tone. If another recording plays, hits can be added.
- **The change halfway** stays, because the versions are made from the finished sound.

Each version is measured. It must differ from the normal sound by at least 1.5 decibels, in the right direction. By its tone and its pattern of loudness, it must be nearer to the normal sound than to every other sound of the kit. It must also pass the tests for all sounds. If no setting fits, the sound gets no versions and the next one is tried, so there can be clearly fewer than you asked for. The list names the measurements under `versions`, the settings under `values`, and the sounds that were tried without success under `without_versions`. **Limitation:** these are numbers, and cannot tell whether a version sounds good to you.

`--again` makes the versions of a sound again together with it. You can change their settings, for example with `--set versions.calm.softness=0.8`. The names are `versions.calm.leave_out`, `versions.calm.softness`, `versions.intense.add` (rows of places that get hits) and `versions.intense.harshness`. ession does not test the result of your own settings. Use `--versions 0` to make only the normal sound again.

## Keeping the rhythm of some recordings

If the hits of a good drum loop are put into a new order, its rhythm often becomes hard to follow. You can therefore mark one or several files as **structural**: `--structure breakbeat --structure drum-loop`, or a tick under **Files that keep their rhythm** on the page. If you mark none, the program names the files with the clearest steady rhythm as a suggestion.

- **What stays.** The hits of a structural recording keep their order and the proportions of their distances in every sound. A bar starts where it starts in the recording. A shorter recording repeats whole, and of a longer one a continuous passage is used. **Limitation:** if the pitch is kept while the speed changes, the calculation can shift the start of a few hits. In a test at 1.27 times the speed, 2 of 24 hits came 9 to 12 milliseconds late. **Limitation:** ession takes the first beat that it finds as the start of a bar. If the recording starts in the middle of a bar, its bars are shifted.
- **What changes.** The recording is fitted to the project tempo, also at half or double speed. Its sound can become harsher or be filtered, and up to 40 percent of its weakest hits can be left out. Its hits can also be replaced by sounds of another recording at the same times. Two of the *Drums* are planned to stay close to the recording, and the first of them, "as it is", is always in the project.
- **The second half.** Only the changes *thin*, *filter* and *harshness* are used, because they keep the strong hits, their order and their times. If the recording is long enough and is heard alone, its own next bars are used instead (`goes on` in the list). They may differ by up to 8 decibels from the first half, and the last bar may not be much louder or quieter than the first one. Otherwise the first half repeats with a small change.
- **What it leads.** In about 70 percent of the plans that need a rhythm, a structural recording gives it: the others play its strong hits, are imprinted by it, or become louder and quieter with it. Several structural recordings share this role. The other plans do without them, for variety.
- **What it is not used for.** It gives no single hits, fills or bass notes, because its pieces would then be heard in a new order. If you mark every file, the groups that need another recording are therefore left out, and the program says so.

If no tempo is typed, the project takes it from the structural recordings. If the tempo of a structural recording cannot be measured with certainty, the recording keeps its own speed. **Limitation:** its hits then need not fall on the beats of the project, and the program tells you so.

## What is in the project

| Name of the tracks | Group | What it is |
| --- | --- | --- |
| Drums | `drums` | A rhythmic recording in a new order, at half speed and lower, or rebuilt from pieces of another one. |
| Perc | `percussion` | Short pieces in an even pattern, or in the rhythm of another recording. |
| Bass | `bass` | Tones moved far down, often distorted. If a pitch was found, it is tuned to a note that all basses share, or to the fifth above it. |
| Imprint | `imprints` | One recording shaped by the rhythm and tone colour of another ([page 20](20-imprinting.md)). |
| Pair | `pairs` | A rhythm and a second sound that act on each other ([page 18](18-two-recordings.md)). In many, the second sound is a recording that was moved down by one or two octaves, and the rhythm makes it quieter or louder. It is called "low" only if at least half of its energy is below 200 hertz. They have the same number and the letters *a* and *b*, and stand next to each other. |
| Texture | `textures` | A sustained sound whose loudness follows a rhythm. |
| Hit | `hits` | A single sound at the start of a bar. |
| Change | `changes` | Fills, sounds that rise to a bar line, loops that break up bar by bar and return to order, and loops that turn into another sound and back. |
| Instrument | `instruments` | A recording that rings, such as a bell or a spring, is played as drums, as a bass line, in chords, or is struck by another recording ([page 22](22-instruments.md)). |

**Every sound starts at time 0 on its own track, and all tracks are muted**, because all of them at once would be far too loud. Release the mute button of the tracks that you want to hear, or press the solo button to hear one alone. The tracks are sorted by group and numbered within it. The credits of your recordings are in the metadata of the project.

Every track is set to a similar loudness, and no sample is higher than 2 decibels below the largest possible value. **Limitation:** several tracks at once can still be too loud together, so lower them in Audacity. The two tracks of a pair are set separately, so their balance is yours to choose.

## What is recorded and what is calculated

In all groups except **Instrument**, you hear recorded sound that was cut, moved, repeated and changed by effects.

In an **Instrument** track, ession first measures at which frequencies a recording rings. It then calculates new tones at these frequencies, and can move them to other notes. What strikes the tones is recorded: a hit of the recording itself or the sound of another recording. The notes of bass lines and chords are chosen by the program. If no other recording leads, the rhythm comes from a pattern generator. The name of the group stands at the start of each track name, for example *Instrument 02 springs, bass line*, so you can always tell these sounds from the others.

Instruments also get the small change halfway. If a structural recording leads one, only *thin*, *filter* and *harshness* are used. With the automatic number of sounds, the instruments come on top. All other sounds are then the same with and without them, as long as the total stays at 60 or less. This is the case for up to 21 files.

Only a recording that rings clearly is used, and this is measured. If there is none, the group is left out and the program says so. To make a project without calculated tones, remove the tick at **Instrument** on the page under **Which kinds of sounds**, or name only the other groups:

```sh
uv run scripts/song_kit.py my_sounds --groups drums,percussion,bass,imprints,pairs,textures,hits,changes
```

## Playing, changing and writing out the sounds

The tab **Play a kit** of the page opens a finished kit again. You hear its sounds together, change the ones you like, and write the chosen ones into a new project.

1. **Open.** Choose a kit from the menu, which shows the newest first, or type the path of its list (`.json`). Kits that you made earlier work too. If a recording is no longer where it was, the page names it. The sounds made from it can then be played but not changed.
2. **Play.** ▶ starts a sound. If others play already, it joins them at the next bar line. The two tracks of a pair start together. **Stop everything** is silent at once. All sounds have one fixed, quiet level, and a limiter (a device that holds back peaks) keeps the sum from distorting. The level is only for listening and is not written into any file.
3. **Change.** Press the name of a sound. **Another one like this** makes a new sound of the same kind from the same recordings. **Density** gives fewer or more hits, **Harshness** a softer or harsher tone, and **Pitch** moves the whole sound, where 12 semitones are an octave. A control that has no effect on a sound is not shown. The changed version takes over at the next bar line. **Original** and **Changed** switch between the two while they play. A [calm or intense version](#calm-and-intense-versions) has its own card beside the normal sound, and can be played and marked like any other. Only the normal sound can be changed.
4. **Write.** Mark the versions that you want with ☆, and press **Write the marked sounds**. You get a new Audacity project beside the first one, with `_picked` in its name, and its own list. A changed track has the word *changed* behind its number. With **Also as WAV files**, each track is also written as a file with exactly the same samples. The first project is never altered.

The hits of a structural recording keep their order and their times. Such a sound can therefore only get more hits if some had been left out before.

**Limitations.** A sound has one changed version, so the next change replaces it, even if it was marked. Write it first if you want to keep it. A change usually takes 3 to 6 seconds, and longer while other programs keep the processor busy. In the first one or two minutes after opening a kit it can take 10 to 40 seconds, because the recordings are then still being prepared. The prepared recordings stay in the folder `audio/prepared`, so this is shorter when you open the kit again. The folder holds at most 1 gigabyte, and what was not used for the longest time goes first. You can delete it at any time. Reloading the page forgets the changes and marks. If Audacity 3 has saved the project of the kit, the page makes the sounds again from the list, so it does not play what you edited there.

## Making a sound again, or varying it

Beside the project lies a list with the same name that ends in `.json`. It holds the settings and random numbers of every sound, also of those that were dropped. This makes four versions of the sounds 3 and 7, of which the first is the one that you know:

```sh
uv run scripts/song_kit.py --again audio/kits/my_sounds/my_sounds_seed1.json --sounds 3,7 --variations 4
```

`--set own.order.change=0.8` changes a setting, with the names that the list shows under `values`. For a sound from two recordings, write `own.0.` or `own.1.` for the settings of the first or the second. **Limitation:** the recordings must still be where they were. Files that you dropped onto the page are therefore copied into the folder `recordings` beside the project.

## How it works

**Listening.** ession measures each file: its hits, its tempo and how certain that is, its pauses, its pitch, its brightness, how long its hits ring on, and how much its tone colour changes. File names are used only for a tempo such as `137 bpm` and for the names of the tracks. From these numbers follow a *kind* and several *roles*, such as "gives the rhythm" or "can be a bass". A kind can be wrong. Then some sounds are less fitting, but the kit still works. Of a file longer than about 56 seconds, one part of 45 seconds is used. The part depends on the seed.

**Planning.** About twice as many sounds as needed are planned. Recordings are drawn at random, but one that fits a role better, or was used less often, is likelier.

**Dropping.** What is too low to be heard is removed from every finished track, because lowering the pitch can create it. A sound is dropped if it is silent, damaged or close to plain noise, if most of its energy is still below 40 hertz, if it is planned as a bass and less than half of its energy is below 200 hertz, if a whole bar of a loop is empty, if its end does not lead into its start, if no small change halfway can be heard in it, or if it is nearly the same as a recording or as another sound. These tests use numbers, and cannot tell whether you will like a sound.

**Choosing.** Each sound is described by its balance of low and high frequencies and by its pattern of loudness over the bar. The set grows one by one, always with the sound that differs most from those already in it. A clear pulse and few pauses count in favour, and so does a recording that has not been used yet. Every usable recording gets at least one sound, unless none of its sounds passes the tests or there are fewer places than files. The program says so if that happens.

## Order that breaks up and returns

A loop in which everything repeats has low *entropy* (a measure of disorder, explained on [page 6](06-markov-chains.md)). A loop in which nothing repeats has high entropy and soon sounds arbitrary. What is interesting is the way from one to the other. The *Change* loops therefore start as a pattern that repeats. With each bar, the chance rises that a piece is exchanged, reversed or repeated quickly. It is highest in the middle and falls again. The random numbers stay the same, so each bar adds to the disorder of the bar before it and does not start anew.

## From your own code

```python
from ession import Audio, Oscillator
from ession.kit import KitSettings, make_kit

if __name__ == "__main__":  # needed because several processes work at once
    Oscillator("sawtooth").generate(110, 3.0).write("audio/in/tone.wav")
    Audio.read("audio/example_1.wav").write("audio/in/example.wav")
    kit = make_kit(["audio/in"], "audio/kit", KitSettings(sounds=4, bars=1))
    print(kit.project, len(kit.summary["sounds"]))
```

To add another kind of sound, write a function that plans it and one that makes it, and register them in `ession/kit/recipes.py`. The table `MIX` in that file says how often each kind of sound occurs and which recordings fit it. The planning, testing, choosing and writing then include it.
