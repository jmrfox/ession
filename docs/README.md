# The ession guide

This guide explains every feature of `ession` in two ways at once: as a tool for computer music, and as a piece of mathematics. For installing the library and for a short overview, see the [main README](../README.md).

## Suggested reading order

**Start here.** These pages explain the parts that all the others use.

1. [Audio basics](01-audio-basics.md): samples, level, layering, cutting and saving.
2. [Oscillators and envelopes](02-oscillators-and-envelopes.md): simple tones, overtones and fades.
3. [Notes, pitch and sequences](03-notes-pitch-and-sequences.md): from note names to frequencies, tempo, and loops of an exact length.

**Order.** These generators make patterns. Most of them use little or no randomness.

4. [Euclidean rhythms](04-euclidean-rhythms.md): beats spread as evenly as possible.
5. [Grain clouds](05-grain-clouds.md): new textures from tiny pieces of a recording.
6. [Markov chains](06-markov-chains.md): choosing the next note with chances. This page also introduces entropy, the measure of disorder.
7. [Tone graphs](07-tone-graphs.md): melodies as paths through a map of pitches.
8. [L-systems](08-l-systems.md): melodies and rhythms that grow from rewriting rules.

**Movement and roughness.** These generators are best used to move or colour organized material.

9. [Poisson events](09-poisson-events.md): events at random times.
10. [Random walks](10-random-walks.md): Brownian motion and the Ornstein–Uhlenbeck process.
11. [Cellular automata](11-cellular-automata.md): pictures from simple rules, turned into sound and rhythm.
12. [Chaos](12-chaos.md): the logistic map and the Lorenz system.

**Putting it together.**

13. [Working with recordings](13-working-with-recordings.md): the command-line scripts, and placing clips on a beat grid.
14. [Harsh but organized](14-harsh-but-organized.md): how to combine the parts into rough music with a clear structure, with a complete example.
15. [The loop lab](15-loop-lab.md): from one recording to finished breakbeat and techno loops with one command.
16. [The loop lab page](16-loop-lab-page.md): make loops from a recording, listen to them and keep the best ones, all in the browser.

If you mainly want to work with your own recordings, read pages 1, 4, 5, 13, 14 and 15 first. If you want loops at once, start with page 16 (in the browser) or page 15 (with one command).

## Which tool for which job?

| I want to... | Page |
| --- | --- |
| get finished loops from one recording | [15](15-loop-lab.md) |
| get finished loops from a recording without writing code | [16](16-loop-lab-page.md) |
| cut up a drum loop and reorder it | [13](13-working-with-recordings.md), [14](14-harsh-but-organized.md) |
| get a rhythm from two numbers | [4](04-euclidean-rhythms.md) |
| turn a recording into a background texture | [5](05-grain-clouds.md) |
| get variations of a riff that I like | [6](06-markov-chains.md), [7](07-tone-graphs.md) |
| move a setting slowly, as a hand on a knob would | [10](10-random-walks.md) |
| let a loop break up and recover | [12](12-chaos.md), [14](14-harsh-but-organized.md) |
| make a rough bass tone | [2](02-oscillators-and-envelopes.md), [11](11-cellular-automata.md), [12](12-chaos.md) |

## How the pages are organized

Each generator page explains the idea in plain words, why a musician would use it, the mathematics, what the code does, a complete example, and how to use it for harsh but organized music. Each limitation is marked in bold next to the statement that it applies to.

The formulas describe what the code does. Where the code differs from the usual textbook definition, the page says so. Numbers introduced with "I measured" or "I checked" come from running the library while this guide was written.

### Symbols used on several pages

| Symbol | Meaning |
| --- | --- |
| $f_s$ | sample rate: samples per second, 44,100 by default |
| $f$ | frequency in hertz (cycles per second) |
| $n$, $N$ | sample or step number, and the total number of them |
| $T$ | tempo in beats per minute |
| $H$ | entropy in bits (on page 11, the hop length) |
| $\lfloor a \rfloor$, $\lceil a \rceil$ | $a$ rounded down, and rounded up, to a whole number |
| $a \bmod b$ | the remainder when $a$ is divided by $b$ |

Every other symbol is defined on the page that uses it. Some letters have different meanings on different pages.

## Running the examples

Every example is a complete script. Save it in the project folder, for example as `my_sound.py`, and run it with `uv run my_sound.py`. The examples write to `audio/docs/`, which git ignores. Some of them read `audio/example_1.wav`, a plain synthetic melody that comes with the project. Replace it with your own recording for more interesting results.

To check that all examples still run after a change to the library, use:

```sh
uv run scripts/check_doc_examples.py
```

It also runs the examples in the main README. It runs them all in a temporary folder, so it does not add files to your project. To draw the figures again, use:

```sh
uv run scripts/make_doc_figures.py
```

## About the references

The bibliographic details of the journal papers and most of the books were checked against the Crossref catalogue or the publisher's or author's page. Checking the details of a source is not the same as reading all of it: I read the abstract or the relevant part of some, and only the catalogue entry of others. The mathematics on these pages is derived in the text or tested against the code, and does not depend on them, except where a page says that a result was proved elsewhere.
