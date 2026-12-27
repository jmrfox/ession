# 15. The loop lab page

Previous: [Harsh but organized](14-harsh-but-organized.md) · [Index](README.md)

The loop lab turns one recording into loops that you can layer in Audacity. This page explains how to use it in the browser. The [main README](../README.md#the-loop-lab-loops-to-layer-in-audacity) explains how the loops are made and how to use the same tool from the command line.

## Starting and stopping

Run this in the project folder:

```sh
uv run scripts/loop_lab_gui.py
```

Your browser opens the page. If it does not, copy the address that the terminal shows, which starts with `http://127.0.0.1`. To stop, press Ctrl+C in the terminal. The loops that you did not save are then deleted. **Limitation:** if you close the terminal window instead, those files can stay behind in your computer's temporary folder, in a folder whose name starts with `ession_loop_lab_`. You can delete it.

The address 127.0.0.1 always means "this computer", so other computers cannot open the page. No public link is made, and the reporting of usage to the makers of Gradio (the library that draws the page) is switched off. Gradio's own list of earlier uses is switched off too.

## 1. Choose a source

Drop a WAV, FLAC or MP3 file onto the page, or type its path and press **Open this path**. Your file is only read, never changed. If a file cannot be opened, the page says why and closes the recording that was open before, so that you do not make loops from the wrong one.

The page then shows:

- the **waveform**, which is the height of the sound wave over time;
- the **hits** that were found, which are moments where the sound suddenly gets louder. They are sorted into low, middle and high by where most of their energy sits in pitch;
- the estimated **tempo** in beats per minute (BPM). Dotted lines on the waveform show the beats. They are left out when there are more than 80, because they would cover the waveform;
- the credit line stored in the file, if there is one.

The tempo is an estimate and can be wrong. If the dotted lines do not fall on the beats that you hear, type the right number in **Tempo of the source** and press Enter. A tempo that is wrong by exactly a factor of two usually matters little, because each style doubles or halves the tempo into its own range. A recording without clear hits, such as a drone, has no estimate, and the field then shows 0. You can leave it at 0.

## 2. Choose the settings

| Control | What it does |
| --- | --- |
| **Density** | How many optional hits play. |
| **Destruction** | How harsh the result is: distortion, coarser sound and ringing echoes. |
| **Drift** | How much the loop changes from bar to bar. At 0, every bar of the drums is the same. |
| **Style** | Breakbeat, hard industrial techno (`techno`), or both. |
| **Bars** | The length of the loop. **Automatic** means 4 bars, or 8 when drift is above 0. Drift needs 8 or 16 bars. |
| **Variations of each style** | How many different loops you get for each style. |
| **Seed** | The number that starts the random choices. The same seed, settings and recording always give the same loops. |
| **Loop tempo** | Sets the speed of the loops directly, for example to match another track. At 0, the loops follow the source. |
| **File format** | WAV (the default), FLAC or MP3. MP3 adds a short silence at both ends, so an MP3 loop does not repeat cleanly. |

Press **Make variations**. This usually takes between 5 and 30 seconds, and longer for many or long loops. **Make different ones** raises the seed by one and makes a new set, which is the quickest way to hear other ideas with the same settings.

Changing a control does nothing until you press one of these two buttons.

## 3. Listen and mark

Each variation has four players: the mix and its low, percussion and texture layers. Each player repeats its loop, and starting one stops the others. **Limitation:** a browser can leave a tiny gap where a loop starts again. The files themselves join exactly (except MP3), so judge the join in Audacity.

Press **Mark as favourite** below a variation that you like. It is added to the list under **Favourites**, and it stays there when you make new variations or open another recording. **Limitation:** reloading the page empties the list, so save first.

## 4. Save

Press **Save favourites** to save every ticked variation in the list. Untick one to leave it out. The default folder is `audio/favourites/` in the project, which git ignores. You can type another folder, and it is created if it does not exist.

Each favourite gets a new folder of its own, named after the recording, style, tempo, seed and variation. If that name is already used, a number is added, so nothing is overwritten. If a save stops early, for example because the disk is full, the page lists what was saved and keeps the rest in the list. The folder holds:

- the mix and the three layers, which are the same files that you heard;
- `loops.json`, a text file with every setting and the exact tempo;
- `index.html`, a small page that plays the four files.

The sound files keep the `artist` and `comment` tags of your recording. Freesound puts its credit line there.

## Using the loops in Audacity

Import the three layers and leave them at time zero. They have the same length, and together at full volume they make the mix.

Set the tempo of the project to the **exact tempo** shown above the players, for example 160.7924 BPM, and not to the rounded one in the file name. The two differ by less than 0.05%, because each sixteenth note is a whole number of samples. With the exact tempo, the grid of Audacity, FL Studio or Reaper stays in line with the loop.

## References

This page uses no outside sources. It describes the page as it was tested while this guide was written.
