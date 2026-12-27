# 16. The loop lab page

Previous: [The loop lab](15-loop-lab.md) · [Index](README.md) · Next: [The auto kit](17-auto-kit.md)

The loop lab cuts a recording into pieces and makes new loops from them. This page explains how to use it in the browser. [Page 15](15-loop-lab.md) explains the methods behind the controls.

## Starting and stopping

Run this in the project folder:

```sh
uv run scripts/loop_lab_gui.py
```

Your browser opens the page. If it does not, copy the address that the terminal shows, which starts with `http://127.0.0.1`. To stop, press Ctrl+C in the terminal. The loops that you did not save are then deleted. **Limitation:** if you close the terminal window instead, those files can stay behind in your computer's temporary folder, in a folder whose name starts with `ession_loop_lab_`. You can delete it.

The address 127.0.0.1 always means "this computer", so other computers cannot open the page. No public link is made, and the reporting of usage to the makers of Gradio (the library that draws the page) is switched off.

## 1. Choose a source

Drop a WAV, FLAC or MP3 file onto the page, or type its path and press **Open this path**. Your file is only read, never changed.

- **Source tempo** is found automatically if it is 0. The page says whether the tempo comes from the file name or is an estimate. An estimate can be wrong, so type the right number if you know it.
- **From** and **To** select a part of the recording in seconds. This is useful for long recordings.

These three fields take effect when you press Enter or leave the field. If a value cannot be used, the page says so, and no loops are made until you correct it.

## 2. Look at the pieces, listen, and exclude bad ones

The waveform shows every cut point as an orange line, with the number of the piece above it. Dotted lines are beats.

- **Click a piece** to hear it. The text below shows its place, its level, and its pitch if pitches were measured.
- **Exclude this piece** takes it out of all new loops, and it turns red. Where the original order would play it, the most similar remaining piece plays instead. **Use all pieces** brings everything back. **Limitation:** if you also use the whole, uncut sound as a piece, as the preset *Percussion from one sound* does, the excluded part is still heard inside it. Exclude the whole sound too (it is the last piece). Overlapping grains share sound in the same way.
- **Zoom in** if the pieces are short. The slider then moves along the recording.
- With the keyboard, select the waveform and use the left and right arrow keys, space to play, and X to exclude.

The waveform follows the settings for cutting at once. **Limitation:** a new cut makes new pieces, so it also clears the exclusions.

## 3. Choose the settings

**What do you want to do?** fills in the controls for one of five uses. All controls stay editable. Controls that do not matter to the chosen method are hidden.

- **How to cut** and **How to order** hold the main controls. Open **Repeats, timing and accents** for phrases, rests, swing and others.
- **What to do to each piece** does nothing until you raise a chance. For example, a chance of 0.2 for **Reverse** plays about one fifth of the pieces backwards. The move of all pieces by semitones and the evening of loudness are also here, and are also off by default.
- **Move notes within the key** is for bass lines. The page says how many pieces have no clear pitch. Those are never moved.
- **Loop** holds the number of variations, the length, the tempo and the seed. **What differs between the variations** lets you compare only the random choices, all ways to order, or an amount of change that rises from 0 to 1.

Changing a control does not change loops that you already made. Press **Make variations** to use the new values. **Make different ones** raises the seed by one, which gives other random choices with the same settings.

## 4. Listen and mark

Every player repeats its loop, and starting one stops the others. If an order uses several patterns at once, each pattern also has its own player and its own file. **Limitation:** a browser can leave a tiny gap where a loop starts again. The files themselves join exactly (except MP3), so judge the join in Audacity.

Press **Mark as favourite** below a loop that you like. It stays in the list when you make new variations or open another recording. **Limitation:** reloading the page empties the list, so save first.

## 5. Save

Press **Save favourites** to save every ticked loop. The default folder is `audio/favourites/` in the project, which git ignores. Each favourite gets a new folder, and nothing is overwritten. The folder holds the sound files that you heard, `loops.json` with every setting, the excluded pieces and the order of the pieces, and `index.html`, a small page that plays the files.

The sound files keep the `artist` and `comment` tags of your recording. Freesound puts its credit line there.

## Using the loops in Audacity

Set the tempo of the project to the **exact tempo** shown above the players, and not to the rounded one in the file name. If a loop has several voices, import them all at time zero. Together at full volume they make the mix.

## The auto kit

At the bottom of the settings is **Auto kit (in development)**, which is closed by default. It is the older automatic drum kit with fixed drum roles and a synthesized techno kick. [Page 17](17-auto-kit.md) describes it. The controls for cutting, ordering and treating pieces do not affect it.

## References

This page uses no outside sources. It describes the page as it was tested while this guide was written.
