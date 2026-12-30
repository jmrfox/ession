# 16. The loop lab page

Previous: [The loop lab](15-loop-lab.md) · [Index](README.md) · Next: [The auto kit](17-auto-kit.md)

The loop lab cuts a recording into pieces and makes new loops from them. This page explains how to use it in the browser. [Page 15](15-loop-lab.md) explains the methods behind the controls. The page has four tabs. **One recording** is described first, and **Two recordings** [further below](#two-recordings). **Song kit** makes a whole project from a folder of recordings and has [its own page](21-song-kits.md). **Play a kit** [plays and changes](21-song-kits.md#playing-changing-and-writing-out-the-sounds) the sounds of such a project.

## Starting and stopping

Run this in the project folder:

```sh
uv run scripts/loop_lab_gui.py
```

Your browser opens the page. If it does not, copy the address that the terminal shows, which starts with `http://127.0.0.1`. To stop, press Ctrl+C in the terminal. The loops that you did not save are then deleted. **Limitation:** if you close the terminal window instead, those files can stay behind in your computer's temporary folder, in a folder whose name starts with `ession_loop_lab_`. You can delete it.

The address 127.0.0.1 always means "this computer", so other computers cannot open the page. No public link is made, and the reporting of usage to the makers of Gradio (the library that draws the page) is switched off.

## 1. Choose a source

Drop a sound file (WAV, FLAC, MP3, M4A, OGG or AIFF) onto the page, or type its path and press **Open this path**. Your file is only read, never changed.

- **Timing** says whether the recording has a tempo of its own: *steady* (one exact tempo), *loose* (a human player, whose beats may drift) or *no tempo* (a drone or a field recording). *Automatic* uses the suggestion that the page shows below. It says how regular the hits are and how regular they must be to rule out chance. It is only a suggestion, so choose what you hear.
- **Source tempo** is the tempo of this recording. At 0 it comes from the file name or is measured. A measured tempo can be half or twice the right one, so type the right number if you know it.
- **Tightness** only matters for loose timing, also if *Automatic* has suggested it. At 0 every beat is taken where it was played, and at 1 the speed changes only smoothly.
- **From** and **To** select a part of the recording in seconds. This is useful for long recordings.

These fields take effect when you press Enter or leave the field. If a value cannot be used, the page says so, and no loops are made until you correct it.

## 2. Look at the pieces, listen, and exclude bad ones

The waveform shows every cut point as an orange line, with the number of the piece above it. Dotted lines are beats, also those of a loose recording. A recording without a tempo has none.

- **Click a piece** to hear it. The text below shows its place, its level, and its pitch if pitches were measured.
- **Exclude this piece** takes it out of all new loops, and it turns red. Where the original order would play it, the most similar remaining piece plays instead. **Use all pieces** brings everything back. **Limitation:** if you also use the whole, uncut sound as a piece, as the preset *Percussion from one sound* does, the excluded part is still heard inside it. Exclude the whole sound too (it is the last piece). Overlapping grains share sound in the same way.
- **Zoom in** if the pieces are short. The slider then moves along the recording.
- With the keyboard, select the waveform and use the left and right arrow keys, space to play, and X to exclude.

The waveform follows the settings for cutting at once. **Limitation:** a new cut makes new pieces, so it also clears the exclusions.

## 3. Choose the settings

**What do you want to do?** fills in the controls for one of five uses. All controls stay editable. Controls that do not matter to the chosen method are hidden.

- **How to cut** and **How to order** hold the main controls. The closed section **Beat grid of the recording** moves the grid, moves cuts from the grid to nearby hits, or moves other cuts onto the grid. Open **Repeats, timing and accents** for phrases, rests, swing and others.
- **Less crowded, softer or harsher** holds three controls that do nothing at first. The first leaves out the weakest hits. The second stops a piece when the next one starts. The third makes the whole loop harsher or softer. It keeps the loudness, but the volume of the finished loop is still set by its highest peak, so the loudness can change a little. It cannot undo distortion that is already in the recording.
- **What to do to each piece** does nothing until you raise a chance. For example, a chance of 0.2 for **Reverse** plays about one fifth of the pieces backwards. The move of all pieces by semitones and the evening of loudness are also here, and are also off by default.
- **Move notes within the key** is for bass lines. The page says how many pieces have no clear pitch. Those are never moved.
- **Loop** holds the number of variations, the length, the project tempo and the seed. The **project tempo** is the tempo of the result. At 0 it is the source tempo, or 120 BPM if the recording has none. **What differs between the variations** lets you compare only the random choices, all ways to order, or an amount of change that rises from 0 to 1.

Changing a control does not change loops that you already made. Press **Make variations** to use the new values. **Make different ones** raises the seed by one, which gives other random choices with the same settings.

## 4. Listen and mark

Every player repeats its loop, and starting one stops the others. If an order uses several patterns at once, each pattern also has its own player and its own file. **Limitation:** a browser can leave a tiny gap where a loop starts again. The files themselves join exactly (except MP3), so judge the join in Audacity.

Press **Mark as favourite** below a loop that you like. It stays in the list when you make new variations or open another recording. **Limitation:** reloading the page empties the list, so save first.

## 5. Save

Press **Save favourites** to save every ticked loop. The default folder is `audio/favourites/` in the project, which git ignores. Each favourite gets a new folder, and nothing is overwritten. The folder holds the sound files that you heard, `loops.json` with every setting, the excluded pieces and the order of the pieces, and `index.html`, a small page that plays the files.

The sound files keep the `artist` and `comment` tags of your recording. Freesound puts its credit line there.

Tick **Also save an Audacity project** to get one more file in each folder, which ends in `.aup3`. It has one track for each recording or voice, with the right tempo and the credits. **Add the mix to the project, muted** adds the mix for comparison.

## Using the loops in Audacity

The easiest way is the project file described above. [Page 19](19-audacity-projects.md) explains it, and what Audacity 4 asks when you open it. If you prefer to import the sound files yourself, set the tempo of the project to the **exact tempo** shown above the players, and not to the rounded one in the file name. If a loop has several voices, import them all at time zero. Together at full volume they make the mix.

## Two recordings

The second tab loads two recordings, A and B, side by side. Each has its own timing, waveform, pieces and settings, which work as described above. At first both stay as they are, cut at their hits. [Page 18](18-two-recordings.md) explains the mathematics.

1. **Open A and B.** Check the timing that the page suggests for each.
2. **Choose a starting point** under *How they act on each other*. It fills in the four boxes: **Rhythm**, **Matching**, **Loudness control** and **Imprint** ([page 20](20-imprinting.md)). Each can be switched on and off, and each has a direction that says which recording leads. The main controls are visible, and **More** opens the others. The imprint shows only the controls that the chosen method uses.
3. **Choose what to compare.** *The interactions* makes every combination of those that are switched on, up to sixteen. *One control, in steps* changes a single control from one value to another and keeps everything else equal. *Only the random choices* keeps the settings.
4. **Set the project.** The project tempo, the bars and the sample rate are shared by all tracks. If one recording is much quieter, choose equal loudness, or change the volume of a track. If one track covers the other, **Make room** lets you hear both in the mix. It is only for listening: the separate tracks and the Audacity project are not changed, so they do not add up to this mix.
5. **Make variations and listen.** Each variation has three players: the mix and one new track for each recording. A line below says what happened, for example how many pieces were replaced and how audible each track is.

Favourites are marked and saved as on the first tab. Each tab has its own list. A saved folder holds the mix, both tracks, `loops.json` and `index.html`, and every file names the credits of both recordings. **Limitation:** the page takes two recordings. For three to eight, use the [command line](18-two-recordings.md).

## The auto kit

At the bottom of the settings of the first tab is **Auto kit (in development)**, which is closed by default. It is the older automatic drum kit with fixed drum roles and a synthesized techno kick. [Page 17](17-auto-kit.md) describes it. The controls for cutting, ordering and treating pieces do not affect it.

## References

This page uses no outside sources. It describes the page as it was tested while this guide was written.
