# 19. Audacity projects

Previous: [Two recordings](18-two-recordings.md) · [Index](README.md) · Next: [Imprinting](20-imprinting.md)

## The idea

[Audacity](https://www.audacityteam.org) is a free program for editing and mixing sound. A **project** is Audacity's own kind of file. It holds several **tracks** (separate sounds that play at the same time) together with the volume and the left-right position of each. ession can write such a file, so that you can open a set of sounds and start mixing, without importing files one by one.

ession does not start or control Audacity. It only writes the file, whose name ends in `.aup3`.

## Which version of Audacity

| Version | What happens when you open the file |
| --- | --- |
| 3.7 | It opens directly. |
| 4 | Audacity says that it is an Audacity 3 project. Press **Save as new project**, and then **Continue**. Audacity makes a converted copy whose name ends in `.aup4`, opens it, and leaves the `.aup3` file as it is. |
| before 3.7 | According to Audacity's source code, these versions refuse the file, because it is marked as made for a newer version. I did not try it. |

I checked one project with three tracks (two stereo, one mono) in versions 4.0.2 and 3.7.9 on Windows. Both opened it without an error. I also compared the file that version 4.0.2 saved with the original: the names, volumes, left-right positions, start times, tempo, sample rate and credits were the same, and so was every sample. **Limitation:** for version 3.7.9 I checked only what the window shows, and not a file that it saved. I did not check macOS or Linux. A project that the command below wrote, with four variations and twelve tracks, also opened in version 4.0.2. The names, order in time and muted mixes were right for the seven tracks that were visible in the window. I did not save that project in Audacity.

ession writes the older format because both versions can open it.

## Mixing loops from the loop lab

**On the page.** Mark the loops that you like, tick **Also save an Audacity project**, and press **Save favourites**. Each favourite gets its own project, inside its own folder.

**With a command.** Make the variations first, listen to them, and then choose by number:

```sh
uv run scripts/loop_lab.py --interact drums.wav machine.wav --out audio/loops/pair
uv run scripts/loop_lab.py --audacity audio/loops/pair --choose 2
```

This writes `pair_v2.aup3` into the folder `audio/loops/pair`.

| Option | Meaning |
| --- | --- |
| `--choose 2,5` | Several variations in one project. They follow each other in time, each on tracks of its own. **Limitation:** they must have the same tempo, because a project has only one. |
| `--mix` | Adds the mix as a muted track (one that is not heard until you release its mute button). |
| `--out NAME.aup3` | Another name or folder for the project. |
| `--replace` | Replaces a project that already exists. Without it, nothing is overwritten. |

What the project contains:

- **One track for each recording**, with its letter and name, if several recordings act on each other. A loop from one recording has one track for each voice, or a single track if it has only one voice.
- **No mix**, unless you ask for it. The mix is the sum of the other tracks (always without [Make room](18-two-recordings.md#make-room-a-help-for-listening), which is only for listening), so hearing both would double the sound.
- **The exact tempo**, so that Audacity's grid of beats matches the loop.
- **The credits** of all sources, in the project's metadata (text information about the sound). **Limitation:** ession copies the credits and does not check the licences.

**Limitation:** if the loops were saved as MP3, the short silence at both ends of an MP3 file is in the project too, so the tracks do not loop cleanly. Use WAV or FLAC.

## From your own code

`write_project` takes any list of tracks. It does not need the loop lab. Each `Track` has a name and a sound, which is an `Audio` object or the path of a sound file. Volume, left-right position, start time and mute are optional.

```python
from ession import Oscillator
from ession.audacity import Track, write_project

low = Oscillator().generate(110, 4.0, 0.5)
high = Oscillator().generate(440, 1.0, 0.3)
high.write("high.wav")

write_project(
    "sketch.aup3",
    [
        Track("Low", low, volume=0.8),
        Track("High", "high.wav", pan=0.5, start=2.0),
        Track("High, spare", high, muted=True),
    ],
    tempo=120,
    tags={"title": "Sketch", "artist": "me"},
    overwrite=True,
)
```

- `volume` multiplies the samples: 1 leaves the level as it is, and 0.5 halves the amplitude (about 6 decibels less).
- `pan` goes from -1 (left) to 1 (right).
- `start` is in seconds. It is rounded to a whole sample.
- The tracks may have different lengths and sample rates. Audacity converts a track with another rate while it plays.
- **Limitation:** a sound must be mono or stereo.

If you give the path of a file, ession reads it in parts, so a long recording does not have to fit into the computer's memory.

## What the code does

An `.aup3` file is an [SQLite](https://www.sqlite.org) database, which is one file that holds tables of data. ession fills two of the tables.

**The sound.** Every channel is cut into blocks of at most 262,144 samples. Samples are stored as 32-bit decimal numbers. These hold every 16-bit and 24-bit sample exactly, so nothing is lost. An `Audio` object calculates with 64-bit numbers, and its samples are rounded to 32 bits. Beside each block, Audacity expects three numbers for every 256 samples $x_1, \dots, x_n$ and again for every 65,536 samples: the lowest value, the highest value, and the RMS (root mean square), a measure of the typical level:

$$\mathrm{RMS} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} x_i^2}.$$

Audacity draws the waveform from these numbers, without reading every sample.

**The description.** One entry describes the project: its tempo, sample rate, credits and tracks, and which blocks belong to which track. It is stored in a compact form that only Audacity uses. I learned it from Audacity's published source code for versions 3.7.9 and 4.0.2 and wrote separate code for it.

The file is first written under a temporary name and gets its real name only when it is complete. ession also refuses to replace a project if there are unsaved changes beside it (a file whose name ends in `.aup3-wal`), because the project is then probably open in Audacity. On Windows, a project that another program holds open cannot be replaced either. The old project then stays as it was, and ession tells you to close it first.

**Limitation:** the format belongs to Audacity and can change. A later version might not open these files in the same way.

## References

- [Audacity's source code](https://github.com/audacity/audacity), tags `Audacity-3.7.9` and `Audacity-4.0.2`.
- [The SQLite file format](https://www.sqlite.org/fileformat2.html).
