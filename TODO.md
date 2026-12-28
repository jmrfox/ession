# ession — TODO

`[x]` means done. Items that exist only in part stay `[ ]` and say **Partial:** with what exists and what is missing.

## Core (done)

- [x] `Audio` base class (numpy arrays, WAV read and write, normalize, trim, concat, mix, plot)
- [x] `Note` dataclass (pitch as Hz or name, duration, amplitude)
- [x] `Oscillator` (sine, square, sawtooth, triangle, attack/release envelope)
- [x] `Sequence` (render notes at tempo, repeat, beat or second durations)
- [x] `pitch` helpers (note name <-> frequency conversion)

## Generators — Probabilistic / Stochastic

- [ ] **Markov chains** — Transition matrices over pitches, chords, or timbral states. Drifting ambient sequences. **Partial:** `MarkovChain` works over pitches and rests (set by hand, uniform, or learned from a melody) and renders to notes or audio; chords and timbral states are not supported.
- [x] **Brownian motion / Ornstein-Uhlenbeck** — Stochastic processes as audio signals or as control signals for synthesis params. (`BrownianMotion`, `OrnsteinUhlenbeck`)
- [ ] **Poisson event triggers** — Sound events (grains, clicks, tones) at random intervals. Varying rate over time for density changes. **Partial:** `PoissonProcess` gives event times, click trains and scattered copies of a sound at a fixed rate; a rate that changes over time is not supported.
- [ ] **Bayesian generative models** — Priors over spectral shapes, sample posterior textures.

## Generators — Cellular Automata

- [ ] **1D automata -> waveforms** — Map each CA row to audio samples or short grains. Evolving textures from Rule 30, Rule 110, etc. **Partial:** `CellularAutomaton.to_waveform` maps rows to samples; mapping rows to short grains is not done.
- [ ] **1D automata -> sequences** — Each cell = pitch/amplitude, each generation = one beat. **Partial:** `CellularAutomaton.to_note_triggers` turns one cell into an on/off rhythm; mapping cells to pitch or amplitude is not done.
- [ ] **2D automata (Game of Life) -> spectrograms** — Time x frequency grid, run Life, invert via ISTFT. **Partial:** `CellularAutomaton.to_spectral` inverts a 1D automaton's grid (rows as time, cells as frequency) via ISTFT; a 2D Game of Life is not implemented.
- [ ] **Continuous automata** — Smooth-valued cells for organic ambient textures.

## Generators — Chaos / Dynamical Systems

- [x] **Logistic map** — Different r values: silence -> periodic tones -> noise. (`LogisticMap`)
- [x] **Lorenz attractor** — Map 3D trajectory to audio parameters or directly to waveform. (`LorenzAttractor`, mono, stereo or control)
- [ ] **Henon map** — Chaotic 2D map as stereo audio or parameter control.

## Generators — Graph-Based

- [x] **Tone graphs** — Directed weighted graph of pitches. Random walks, shortest paths, Eulerian paths as melodies.
- [ ] **Signal flow graphs** — DAG of DSP nodes (oscillators, filters, mixers, delays). Modular synth in code.
- [ ] **Spectral graphs** — Graph Laplacian eigenvalues as frequency components of drones.

## Generators — Pure Math

- [x] **L-systems** — Fractal string rewriting interpreted as musical instructions (pitch shifts, duration changes).
- [x] **Euclidean rhythms** — Bjorklund algorithm for beat patterns.
- [ ] **Number theory sequences** — Prime gaps, Fibonacci, Collatz trajectories as pitch sequences.
- [ ] **Exotic Fourier synthesis** — Timbres from Weierstrass functions, Dirichlet series, zeta function zeros as harmonics.
- [ ] **Iterated function systems** — Fractal point sets as time-frequency pairs.

## Generators — Neural / Learned

- [ ] **Tiny autoencoders** — Train on spectrograms, sample latent space for new textures.
- [ ] **RNN / LSTM sequence generation** — Train on note/feature sequences, sample for non-repeating ambient.
- [ ] **Neural ODEs** — Continuous dynamical system, integrate trajectory as audio parameter curves.

## Granular / Microsound

- [x] **Grain cloud engine** — Chop audio into tiny grains (1-100ms), scatter with controlled params (pitch, position, density, pan). See `ession.generators.GrainCloud` and `scripts/grain_cloud.py`.
- [ ] **Concatenative synthesis** — Corpus of micro-sounds, stitch by similarity metrics.

## Sample Support

- [x] **Sample loader** — Read audio files into Audio objects for use as source material. (`Audio.read`)
- [ ] **Sample manipulation** — Pitch shift, time stretch, reverse, chop. **Partial:** chopping exists as `Audio.trim` and `scripts/chop_audio.py`; pitch shift, time stretch and reverse are not implemented.

## Loop lab

- [x] **Slicer** — Cut one recording, order the pieces, and change them only if asked (`ession.looplab`, pages 15 and 16).
- [ ] **Two or more recordings** — Let recordings interact: the rhythm of one with the sounds of another, matching pieces, loudness control, shared pitch or spectrum, call and response. **Partial:** rhythm, matching, loudness control (page 18) and imprinting (page 20) exist; shared pitch or spectrum and call and response do not. The page takes two recordings, and the command line up to eight.
- [x] **Audible layers** — Report how audible each track is, make room for covered tracks in the played mix only, leave out weak hits, shorten overlapping pieces, and set the harshness of each recording (page 18). **Not yet judged by listening.**
- [x] **Audacity project** — Write an Audacity project with one track for each recording.
- [x] **Song kit** — From a folder of recordings to one Audacity project with many varied sounds (`ession.kit`, page 21).
- [ ] **Auto kit** — The automatic drum kit gives similar drums for different recordings. It is kept as a separate feature that is off by default.

## Infrastructure

- [x] **`ession/generators/` subpackage** — Organize generator modules.
- [ ] **Effects pipeline** — Chain pedalboard effects on Audio objects.
- [ ] **Mixer / layering tools** — Multi-track composition helpers beyond Audio.mix.
