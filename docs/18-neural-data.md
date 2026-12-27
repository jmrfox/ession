# Neural data as a control source

This page explains how recordings from the brain can steer a loop. The feature is an experiment in `ession.neuro` and is not part of the loop lab page.

## The idea

A **spike** is the short electrical pulse with which a neuron signals. The spikes of one neuron look almost random. Averages over many neurons, or over many repetitions of the same behaviour, are organized. The mappings use those averages, and a setting called **shuffle** removes the organization again, so that you can hear what it contributes.

The data comes from the public [DANDI archive](https://dandiarchive.org). Only the needed parts of two large files are fetched, about 100 MB in total, and small excerpts are kept in `.cache/neuro/`, which git ignores. **Limitation:** the program refuses to receive more than 500 MB in total, counted over all runs in `.cache/neuro/transferred.jsonl`.

```sh
uv run --extra neuro scripts/neuro_fetch.py
uv run scripts/neuro_loops.py my_break.wav --mapping reach --shuffle 0 0.5 1
```

## The four mappings

A **trial** is one repetition: one reach of the arm, one run along a track, or one cycle of a brain rhythm.

| Mapping | Data | What it controls |
| --- | --- | --- |
| `reach` | motor cortex of a monkey, one reach per bar | Neurons that peak early, in the middle and late form three voices. Each voice plays the steps in which its neurons fire most. |
| `trajectory` | motor cortex, one average reach over the whole loop | The first two principal components (the patterns across neurons that explain most of the change) set the destruction and the density in every beat. |
| `sequence` | hippocampus of a rat, one run along a track per bar | The stage of the run that best explains the spikes chooses the piece. |
| `theta` | hippocampus, theta rhythm (6 to 11 cycles per second) | As `reach`, with one cycle per bar. **Limitation:** one cycle holds too few spikes, so each bar is the average of 75 cycles. |

## Shuffle

Shuffle is a number $s$ from 0 to 1. Each spike moves, with chance $s$, to a uniformly random time in its own trial. Every neuron keeps its number of spikes in every trial. The timing within the trial, the order of the neurons and the pauses between spikes are lost.

What a mapping learns, such as which neurons form a voice, comes from real trials that are not played. It does not depend on $s$.

In `reach` and `theta`, the activity $a_k$ of a voice at step $k$ is its firing rate compared with its usual rate. The steps with the largest $a_k + \lambda g_k$ play, where $\lambda$ is the setting `luck` and $g_k$ are random numbers from a Gumbel distribution. With $\lambda = 0$ the most active steps always play. Otherwise the chance that a step is drawn first is proportional to $e^{a_k/\lambda}$.

I measured how many hits two bars of the same kind share (hits in common, divided by places where either has a hit). The means over 8 seeds were 60% for real and 14% for shuffled data with `reach`, 44% and 16% with `theta`, and 36% and 9% with `sequence`, where the piece must match too.

## Credits

Both datasets have the CC-BY 4.0 licence. Name the authors if you publish a loop made with them.

- Churchland, Mark; Kaufman, Matthew (2022) MC_Maze. DANDI 000128, version 0.220113.0400. <https://doi.org/10.48324/dandi.000128/0.220113.0400>
- Grosmark, Andres D.; Buzsáki, György (2026) Diversity in neural firing dynamics supports both rigid and learned hippocampal sequences. DANDI 000044, version 0.261106.0236. <https://doi.org/10.48324/dandi.000044/0.261106.0236>
