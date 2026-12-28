# 21. Song kits

Previous: [Imprinting](20-imprinting.md) · [Index](README.md)

## The idea

A **song kit** is one Audacity project with many different sounds, made from a folder of your own recordings. You choose the folder and press one button. Then you open the project, and build a song from what you like. You do not have to tune anything, because ession makes more sounds than it needs, drops the bad ones and keeps a varied set.

All sounds have one tempo and one sample rate. Every track starts at time 0 and lasts a whole number of bars, so you can move it, copy it and put tracks on top of each other at once. Loops repeat without a gap. Nothing is added that does not come from your recordings.

## Making one

**On the page:** run `uv run scripts/loop_lab_gui.py`, open the tab **Song kit**, type a folder or drop files, and press **Make the project**.

**With a command:**

```sh
uv run scripts/song_kit.py my_sounds
```

The project goes into `audio/kits/my_sounds/`. ession does not start Audacity. You open the file yourself. An earlier project is never replaced: a new one gets a number at the end of its name.

ession reads WAV, FLAC, MP3, OGG and AIFF files. It takes the files directly in the folder, not those in folders inside it. A file that cannot be read is named and skipped. **Limitation:** `.m4a` files are among these, because no library of the project can read them. Convert them to WAV or FLAC first.

The result depends on a **seed**, the number from which all random choices start. The same files, settings and seed give the same set. Another seed gives another set:

```sh
uv run scripts/song_kit.py my_sounds --seed 2
```

## The controls

| Option | Meaning |
| --- | --- |
| `--sounds 40` | How many sounds, up to 120. Automatic gives 21 for 3 files and 52 for 20. |
| `--tempo 140` | The project tempo in beats per minute (BPM). Automatic takes the tempo of the rhythmic recording that is nearest to the others. A loop of 80 BPM also fits a project with 160, so the result can be twice or half of what you expect. |
| `--bars 8` | The usual length of a loop: 1, 2, 4, 8 or 16 bars of four beats. Single hits and fills are shorter, and sounds that develop last at least 8 bars. |
| `--wild 0.8` | From 0 (close to the recordings) to 1 (strongly changed). |
| `--groups drums,bass` | Only some groups of sounds (see below). |
| `--stems` | Also writes every track as a WAV file. |
| `--listen` | Only describes the files. |
| `--kind "file.wav=tonal"` | Corrects the kind of a file: `loop`, `hit`, `tonal`, `texture` or `changing`. |

## What is in the project

| Name of the tracks | Group | What it is |
| --- | --- | --- |
| Drums | `drums` | A rhythmic recording in a new order, at half speed and lower, or rebuilt from pieces of another one. |
| Perc | `percussion` | Short pieces in an even pattern, or in the rhythm of another recording. |
| Bass | `bass` | Tones moved far down, often distorted. If a pitch was found, it is tuned to a note that all basses share, or to the fifth above it. |
| Imprint | `imprints` | One recording shaped by the rhythm and tone colour of another ([page 20](20-imprinting.md)). |
| Pair | `pairs` | A rhythm and a second sound that act on each other ([page 18](18-two-recordings.md)). In many, the second sound is a recording that was moved down by one or two octaves, and the rhythm makes it quieter or louder. They have the same number and the letters *a* and *b*, and stand next to each other. |
| Texture | `textures` | A sustained sound whose loudness follows a rhythm. In some, the rhythm grows and disappears again. |
| Hit | `hits` | A single sound at the start of a bar. |
| Change | `changes` | Fills, sounds that rise to a bar line, loops that break up bar by bar and return to order, and loops that turn into another sound and back. |

**Every sound starts at time 0 on its own track, and all tracks are muted**, because all of them at once would be far too loud. Release the mute button of the tracks that you want to hear, or press the solo button to hear one alone. The tracks are sorted by group and numbered within it. The credits of your recordings are in the metadata of the project.

Every track is set to a similar loudness, and no sample is higher than 2 decibels below the largest possible value. **Limitation:** several tracks at once can still be too loud together, so lower them in Audacity. The two tracks of a pair are set separately, so their balance is yours to choose.

## Making a sound again, or varying it

Beside the project lies a list with the same name that ends in `.json`. It holds the settings and random numbers of every sound, also of those that were dropped. This makes four versions of the sounds 3 and 7, of which the first is the one that you know:

```sh
uv run scripts/song_kit.py --again audio/kits/my_sounds/my_sounds_seed1.json --sounds 3,7 --variations 4
```

`--set own.order.change=0.8` changes a setting, with the names that the list shows under `values`. For a sound from two recordings, write `own.0.` or `own.1.` for the settings of the first or the second. **Limitation:** the recordings must still be where they were. Files that you dropped onto the page are therefore copied into the folder `recordings` beside the project.

## How it works

**Listening.** ession measures each file: its hits, its tempo and how certain that is, its pauses, its pitch, its brightness, how long its hits ring on, and how much its tone colour changes. File names are used only for a tempo such as `137 bpm` and for the names of the tracks. From these numbers follow a *kind* and several *roles*, such as "gives the rhythm" or "can be a bass". A kind can be wrong. Then some sounds are less fitting, but the kit still works. Of a file longer than about 56 seconds, one part of 45 seconds is used. The part depends on the seed.

**Planning.** About 1.7 times as many sounds as needed are planned. Recordings are drawn at random, but one that fits a role better, or was used less often, is likelier.

**Dropping.** A sound is dropped if it is silent, damaged or close to plain noise, if a whole bar of a loop is empty, if its end does not lead into its start, or if it is nearly the same as a recording or as another sound. These tests use numbers, and cannot tell whether you will like a sound.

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
