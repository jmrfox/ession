"""Tests of the instruments made from recordings, with synthetic sounds."""

from dataclasses import replace

import numpy as np
import pytest

from ession import Audio
from ession import instrument as made
from ession.instrument import (
    DEFAULTS, HIGH, LOW, USES, Instrument, Rhythm, Tone, judge, saturated,
)

SR = 22050
STEP = 2000
BAR = 16 * STEP


def bell(seconds=2.0, rate=SR, tones=((310, 2.0), (823, 1.5), (1890, 1.2), (4210, 0.8), (6100, 0.6))):
    t = np.arange(round(seconds * rate)) / rate
    return Audio(sum(0.1 * 10 ** (-3 * t / d) * np.sin(2 * np.pi * f * t) for f, d in tones), rate)


def noise(n, seed=0):
    return np.random.default_rng(seed).normal(0, 0.1, n)


def drum_loop(steps=(0, 4, 7, 12), bars=2):
    """Bursts of noise on the given sixteenth notes of every bar."""
    out = np.zeros(bars * BAR)
    for bar in range(bars):
        for k, step in enumerate(steps):
            at = bar * BAR + step * STEP
            out[at : at + 1500] += noise(1500, k) * np.exp(-np.arange(1500) / 250)
    return Audio(out, SR).to_stereo()


def share_above(audio, hz):
    power = (np.abs(np.fft.rfft(audio.data, axis=0)) ** 2).sum(axis=1)
    return power[np.fft.rfftfreq(len(audio), 1 / audio.sample_rate) > hz].sum() / power.sum()


def level(data, start, count):
    return np.sqrt(np.mean(np.take(data, np.arange(start, start + count), axis=0, mode="wrap") ** 2))


@pytest.fixture(scope="module")
def instrument():
    return Instrument.from_recording(bell(), SR)


@pytest.fixture(scope="module")
def pattern():
    return Rhythm.from_pattern(STEP, 2, SR, seed=1)


WAYS = {
    "drums": lambda i, r, **k: i.drums(r, **k),
    "bass": lambda i, r, **k: i.bass(r, **k),
    "chords": lambda i, r, **k: i.chords(r.length, **k),
    "driven": lambda i, r, **k: i.driven(drum_loop(), **k),
}


# ── Judging ──────────────────────────────────────────────────────


def test_a_bell_is_suitable_and_noise_is_not():
    ringing, plain = judge(bell()), judge(Audio(noise(2 * SR), SR))
    assert ringing.suitable and ringing.clarity > 0.9 and ringing.places and ringing.hits
    assert set(ringing.uses) == set(USES) and min(ringing.uses.values()) > 0
    assert not plain.suitable and plain.clarity < 0.1
    assert set(plain.uses.values()) == {0.0}


def test_the_clear_part_of_a_recording_is_found():
    data = np.r_[noise(3 * SR), np.zeros(SR // 2), 3 * bell().data[:, 0]]
    judged = judge(Audio(data, SR))
    assert judged.places[0] == pytest.approx(3.5, abs=1.2)
    assert judged.places[0] > 3.4


def test_bells_between_many_loud_noises_are_found():
    data = np.tile(np.r_[1.5 * noise(SR), bell(1.0).data[:, 0]], 30)
    judged = judge(Audio(data, SR))
    assert judged.suitable
    assert all(place % 2 >= 1 for place in judged.places)


def test_a_gliding_tone_is_less_clear_than_a_steady_one():
    t = np.arange(2 * SR) / SR
    glide = Audio(0.3 * np.sin(2 * np.pi * (300 * t + 400 * t**2)), SR)
    steady = Audio(0.3 * np.sin(2 * np.pi * 600 * t), SR)
    assert judge(glide).clarity < 0.5 < 0.9 < judge(steady).clarity


def test_the_uses_follow_the_measurements():
    one = judge(bell(tones=((220, 3.0),)))
    rich = np.geomspace(300, 5000, 14)
    many = judge(bell(tones=[(f, 0.6) for f in rich]))
    assert many.tones > 5 > 1.5 > one.tones
    assert many.uses["drums"] > one.uses["drums"]
    assert one.uses["bass"] > many.uses["bass"]
    assert one.uses["chords"] > many.uses["chords"]


@pytest.mark.parametrize("data", [np.zeros(SR), np.zeros(10), np.full(SR, np.nan)])
def test_empty_recordings_are_refused(data):
    audio = Audio(data, SR)
    assert not judge(audio).suitable
    with pytest.raises(ValueError, match="ring"):
        Instrument.from_recording(audio, SR)


# ── Rhythm ───────────────────────────────────────────────────────


def test_a_loop_that_leads_keeps_its_times_also_at_the_seam():
    rhythm = Rhythm.from_loop(drum_loop())
    wanted = np.array([b * BAR + s * STEP for b in range(2) for s in (0, 4, 7, 12)])
    assert len(rhythm.starts) == len(wanted)
    # A hit at the seam can be found a little before it, which is at the end of the loop.
    away = np.abs(rhythm.starts[:, None] - wanted)
    assert np.minimum(away, 2 * BAR - away).min(axis=0).max() <= 0.002 * SR


def test_the_times_are_right_when_the_analysis_raises_the_sample_rate():
    loop = drum_loop()
    slow = Audio(loop.data, 6000)
    starts = Rhythm.from_loop(slow).starts
    wanted = np.array([b * BAR + s * STEP for b in range(2) for s in (4, 7, 12)])
    assert np.abs(starts[:, None] - wanted).min(axis=0).max() <= 0.003 * 6000


def test_the_strike_of_an_instrument_starts_with_its_hit():
    late = Audio(np.r_[np.zeros(round(0.511 * SR)), bell().data[:, 0]], SR)
    for voice in Instrument.from_recording(late, SR).voices:
        level = np.abs(voice.strike).max(axis=1)
        assert np.argmax(level > 0.2 * level.max()) < 0.004 * SR


def test_a_loop_without_hits_can_still_strike(instrument):
    steady = Audio(np.stack([noise(BAR)] * 2, axis=1), SR)
    with pytest.raises(ValueError, match="cannot lead"):
        Rhythm.from_loop(steady)
    out = instrument.driven(steady).data
    assert out.shape == (BAR, 2) and np.abs(out).max() > 0.05


def test_a_loop_without_hits_cannot_lead():
    with pytest.raises(ValueError, match="cannot lead"):
        Rhythm.from_loop(Audio(np.zeros((BAR, 2)), SR))


@pytest.mark.parametrize("style", ["breakbeat", "techno", "euclid"])
def test_patterns_are_repeatable_and_have_no_empty_notes(style):
    one, same = (Rhythm.from_pattern(STEP, 4, SR, 3, style) for _ in range(2))
    assert np.array_equal(one.starts, same.starts) and np.array_equal(one.levels, same.levels)
    assert one.length == 4 * BAR and one.starts.max() < one.length
    assert one.lengths(apart=True).min() > 0
    assert one.single().lengths().min() >= 0.03 * SR


def test_even_patterns_have_the_wanted_number_of_notes():
    rhythm = Rhythm.from_pattern(STEP, 3, SR, 1, "euclid", pulses=7)
    assert len(rhythm.starts) == 21 and rhythm.starts[0] == 0


def test_thinning_keeps_the_strongest_notes(pattern):
    fewer = pattern.thinned(0.4)
    assert len(fewer.starts) == pytest.approx(0.4 * len(pattern.starts), abs=2)
    assert np.isin(fewer.starts, pattern.starts).all()
    assert fewer.levels.min() >= np.median(pattern.levels)
    with pytest.raises(ValueError, match="share"):
        pattern.thinned(0)


@pytest.mark.parametrize("bars", [2, 4, 8])
def test_thinning_leaves_no_bar_empty(bars):
    """The first bars once kept all notes, and the last ones almost none."""
    even, led = Rhythm.from_pattern(STEP, bars, SR, 1, "euclid", pulses=7), Rhythm.from_loop(drum_loop(bars=bars))
    for share in (0.35, 0.55, 0.8):
        assert np.ptp(np.bincount(even.thinned(share).starts // BAR, minlength=bars)) == 0
        kept = np.bincount(led.thinned(share).starts // BAR, minlength=bars)
        assert kept.min() > 0 and abs(kept[: bars // 2].sum() - kept[bars // 2 :].sum()) <= 2


# ── Playing ──────────────────────────────────────────────────────


@pytest.mark.parametrize("way", ["drums", "bass"])
def test_notes_do_not_start_with_a_jump(way):
    """The recording ends while it still sounds, which once became a click at the start of every strike."""
    t = np.arange(SR) / SR
    ringing = Instrument.from_recording(Audio(0.2 * np.sin(2 * np.pi * 310 * t + 1), SR), SR)
    rhythm = Rhythm.from_pattern(STEP, 1, SR, 1, "euclid", pulses=3)
    out = getattr(ringing, way)(rhythm, Tone(roughness=0, attack=0), seed=1).data
    steps = np.abs(out - np.roll(out, 1, axis=0)).max(axis=1)
    assert steps[rhythm.starts].max() < 1.2 * np.quantile(steps, 0.99)


@pytest.mark.parametrize("way", WAYS)
def test_every_way_gives_a_repeatable_loop_with_a_sound_level(way, instrument, pattern):
    out = WAYS[way](instrument, pattern, seed=4)
    assert out.data.shape == (pattern.length, 2) and out.sample_rate == SR
    assert np.isfinite(out.data).all()
    assert 0.05 < np.abs(out.data).max() <= 0.871
    assert np.array_equal(out.data, WAYS[way](instrument, pattern, seed=4).data)


def test_rounding_below_zero_does_not_damage_chords(instrument, monkeypatch):
    """A running average of energies can end a little below 0. The whole result was then silent."""
    average = made.uniform_filter1d
    monkeypatch.setattr(made, "uniform_filter1d", lambda x, n: average(x, n) - 1.001 * average(x, n).min())
    assert np.abs(instrument.chords(2 * BAR).data).max() > 0.05


@pytest.mark.parametrize("way", ["chords", "driven"])
def test_the_seam_is_as_smooth_as_the_rest(way, instrument, pattern):
    leader = Audio(np.roll(drum_loop().data, 3 * STEP, axis=0), SR)  # no hit at the seam
    out = (instrument.driven(leader) if way == "driven" else instrument.chords(pattern.length)).data
    bend = np.abs(np.diff(np.r_[out[-3:], out[:3]], n=2, axis=0)).max()
    assert bend <= np.abs(np.diff(out, n=2, axis=0)).max()


def test_saturation_treats_the_loop_as_a_circle():
    """Turning the loop and then saturating it is the same as the other way round."""
    data = np.stack([noise(9001, 1), noise(9001, 2)], axis=1)
    turned = np.roll(saturated(data, SR, 15, 9.0), 3000, axis=0)
    assert np.allclose(saturated(np.roll(data, 3000, axis=0), SR, 15, 9.0), turned, atol=1e-5)


@pytest.mark.parametrize("tones", [((440, 3.0),), ((310, 2.0), (823, 1.5), (1890, 1.2), (4210, 0.8))])
def test_a_bass_is_low(tones, pattern):
    made = Instrument.from_recording(bell(tones=tones), SR)
    for tone in (None, Tone(brightness=0.75, roughness=0.95, attack=0.7)):
        assert share_above(made.bass(pattern, tone, seed=2), 200) < 0.5


def test_a_long_high_tone_does_not_cover_the_rest(pattern):
    made = Instrument.from_recording(bell(tones=((300, 3.0), (3000, 3.0))), SR)
    out = made.driven(drum_loop(), Tone(attack=0, roughness=0.2, decay=3.0))
    power = (np.abs(np.fft.rfft(out.data, axis=0)) ** 2).sum(axis=1)
    hz = np.fft.rfftfreq(len(out), 1 / SR)
    assert power[abs(hz - 3000) < 60].sum() < 0.08 * power.sum()


@pytest.mark.parametrize("way", WAYS)
def test_both_sides_are_equally_loud_and_no_peak_is_too_high(way, instrument, pattern):
    out = WAYS[way](instrument, pattern, seed=2).data
    left, right = np.sqrt((out**2).mean(axis=0))
    assert abs(20 * np.log10(left / right)) < 1.5
    between = np.fft.irfft(np.fft.rfft(out, axis=0), 8 * len(out), axis=0) * 8
    assert np.abs(between).max() < 1


def test_chords_have_no_gaps_and_follow_the_seed():
    """The pauses and the note of the recording must not decide how the chords sound."""
    tone = bell(1.0, tones=((850, 0.6), (1700, 0.5))).data[:, 0]
    made = Instrument.from_recording(Audio(np.r_[tone, np.zeros(2 * SR), tone], SR), SR)
    outs = [made.chords(4 * SR, seed=seed).data for seed in range(4)]
    for out in outs:
        parts = np.sqrt((out.reshape(16, -1) ** 2).mean(axis=1))
        assert parts.min() > 0.1 * parts.max()
    likeness = np.corrcoef([out.ravel() for out in outs]) - np.eye(4)
    assert np.abs(likeness).max() < 0.7


def test_a_note_rings_over_the_seam(instrument):
    last = Rhythm(np.array([2 * BAR - 1000]), np.ones(1), np.zeros(1, int), 2 * BAR, SR)
    out = instrument.bass(last, Tone(decay=2.0, roughness=0, attack=0)).data
    assert level(out, 0, 2000) > 0.2 * level(out, 2 * BAR - 1000, 1000)


@pytest.mark.parametrize("way", WAYS)
def test_another_seed_or_leader_changes_the_result(way, instrument, pattern):
    made = [WAYS[way](instrument, pattern, seed=s).data[:, 0] for s in (1, 5)]
    if way == "driven":
        made.append(instrument.driven(drum_loop((0, 3, 6, 11)), seed=1).data[:, 0])
    for other in made[1:]:
        assert abs(np.corrcoef(made[0], other)[0, 1]) < 0.8


@pytest.mark.parametrize("way", ["drums", "bass", "driven"])
def test_the_result_follows_the_loop_that_leads(way, instrument):
    leader = drum_loop((0, 8))
    rhythm, tone = Rhythm.from_loop(leader), Tone(decay=0.15)
    out = instrument.driven(leader, tone) if way == "driven" else getattr(instrument, way)(rhythm, tone)
    for start in (0, 8 * STEP, BAR, BAR + 8 * STEP):
        assert level(out.data, start, 2000) > 4 * level(out.data, start - 3000, 2000)


# ── Settings ─────────────────────────────────────────────────────


@pytest.mark.parametrize("way", WAYS)
def test_brightness_makes_the_result_brighter(way, instrument, pattern):
    dull, bright = (
        share_above(WAYS[way](instrument, pattern, tone=replace(DEFAULTS[way], brightness=b, attack=0)), 4000)
        for b in (0.1, 0.9))
    assert bright > 5 * dull


def test_roughness_adds_overtones():
    t = np.arange(SR) / SR
    tone = np.sin(2 * np.pi * 200 * t)[:, None]
    rough = Audio(saturated(tone, SR, 15), SR)
    assert share_above(Audio(tone, SR), 300) < 1e-6
    assert share_above(rough, 300) > 0.03
    assert np.sqrt(np.mean(rough.data**2)) == pytest.approx(np.sqrt(0.5), rel=1e-3)
    # All new frequencies are whole multiples of 200 hertz. Wrong tones would lie between them.
    power = np.abs(np.fft.rfft(rough.data[:, 0])) ** 2
    assert np.delete(power, np.arange(0, len(power), 200)).sum() < 1e-4 * power.sum()


def test_attack_adds_the_recorded_hit(instrument):
    rhythm = Rhythm.from_loop(drum_loop())
    soft, hard = (instrument.bass(rhythm, Tone(attack=a, roughness=0, decay=1.0)).data for a in (0.0, 1.0))
    crest = [np.abs(x).max() / np.sqrt(np.mean(x**2)) for x in (soft, hard)]
    assert crest[1] > crest[0]


def test_decay_makes_the_notes_longer(instrument):
    rhythm = Rhythm(np.array([0]), np.ones(1), np.zeros(1, int), BAR, SR)
    short, long = (instrument.drums(rhythm, Tone(decay=d, roughness=0, attack=0)).data for d in (0.1, 1.0))
    after = [level(x, 5000, 3000) / level(x, 0, 2000) for x in (short, long)]
    assert after[1] > 10 * after[0]


def test_the_high_sound_is_higher_than_the_low_one(instrument):
    def only(sound):
        one = Rhythm(np.array([0]), np.ones(1), np.array([sound]), BAR, SR)
        out = instrument.drums(one, Tone(roughness=0, attack=0)).data
        power = (np.abs(np.fft.rfft(out, axis=0)) ** 2).sum(axis=1)
        return np.average(np.fft.rfftfreq(len(out), 1 / SR), weights=power)
    assert only(HIGH) > 2 * only(LOW)


@pytest.mark.parametrize("wrong", [{"brightness": 2}, {"roughness": -1}, {"attack": 1.1}, {"decay": 0}])
def test_wrong_settings_are_refused(wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        Tone(**wrong)


def test_sample_rates_and_lengths_have_to_fit(instrument, pattern):
    with pytest.raises(ValueError, match="samples per second"):
        instrument.drums(replace(pattern, rate=44100))
    with pytest.raises(ValueError, match="length"):
        instrument.chords(BAR, leader=drum_loop())
    with pytest.raises(ValueError, match="follow"):
        instrument.driven(drum_loop(), follow=2)
