#!/usr/bin/env python3
"""Makes up songs in known keys for the key network to train on, beside the real ones.

    training/synth_key_songs.py FOLDER [--count 800] [--seed 1] [--jobs 6]

Writes FOLDER/synth/audio/synth-<number>.wav, thirty seconds each at 22.05 kHz, and FOLDER/synth/keys.tsv
(`name <tab> key`, 0 to 11 for C to B major and 12 to 23 for C to B minor). training/key_dataset.py lists them once
`astx_ks --key-features FOLDER/features/synth FOLDER/synth/audio/*.wav` has made their features.

Needs NumPy. The real sets are dance music and thirty-second genre clips; these are what they are short of: a chord
progression that says its key plainly, on keys, pads, plucks or bells, with a bass (often a long sliding 808), a
melody from the scale and drums, at any tempo and a little off concert pitch. Each song's number decides everything
in it, so the same count and seed give the same songs.
"""

import argparse
import multiprocessing
import pathlib
import wave

import numpy as np

RATE, SECONDS = 22050, 30
MAJOR, MINOR = (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10)

# Progressions as scale degrees from 1. In a minor key a 5 may be played major, with the raised seventh.
PROGRESSIONS = {
    False: [(1, 5, 6, 4), (1, 4, 5, 1), (1, 6, 4, 5), (1, 4, 1, 5), (2, 5, 1, 1), (1, 5, 4, 1), (1, 3, 4, 5), (1, 4, 6, 5),
            (1, 1, 4, 5), (1, 6, 2, 5), (1, 4, 5, 4), (1, 5, 6, 3, 4, 1, 4, 5), (1, 2, 4, 1), (4, 5, 1, 1)],
    True: [(1, 6, 3, 7), (1, 4, 5, 1), (1, 7, 6, 5), (1, 6, 7, 1), (1, 4, 7, 3), (1, 3, 7, 6), (1, 7, 6, 7), (1, 1, 6, 7),
           (1, 4, 1, 5), (1, 6, 4, 5), (1, 5, 1, 4), (1, 1, 4, 4), (1, 7, 1, 7), (1, 2, 5, 1), (1, 4, 6, 5), (1, 1, 6, 5)],
}


def hz(midi, a4):
    return a4 * 2.0 ** ((midi - 69) / 12.0)


def envelope(length, kind, rng):
    """How a note's loudness goes: struck and dying away, held, or short."""
    t = np.arange(length) / RATE
    attack = {"keys": 0.005, "pluck": 0.003, "bell": 0.002, "pad": rng.uniform(0.08, 0.4), "lead": 0.02, "bass": 0.01}[kind]
    decay = {"keys": rng.uniform(0.6, 1.8), "pluck": rng.uniform(0.12, 0.4), "bell": rng.uniform(0.5, 1.5), "pad": 1e9,
             "lead": 1e9, "bass": rng.uniform(0.5, 3.0)}[kind]
    shape = np.minimum(1.0, t / attack) * np.exp(-t / decay)
    release = min(length, int(0.03 * RATE))
    shape[length - release:] *= np.linspace(1.0, 0.0, release)
    return shape


def tone(frequency, length, kind, colour, rng, slide=0.0):
    """One note: a stack of partials, how many and how fast they fall away set by the colour."""
    t = np.arange(length) / RATE
    phase = 2 * np.pi * frequency * t

    if slide:
        # An 808 slides down onto its note.
        phase += 2 * np.pi * frequency * slide * 0.05 * (1 - np.exp(-t / 0.05))

    if kind == "bell":
        partials = [(1.0, 1.0), (2.76, 0.5), (5.4, 0.25), (8.93, 0.12)]
    else:
        count = colour["partials"]
        partials = [(h, 1.0 / h ** colour["fall"]) for h in range(1, count + 1) if not (colour["odd"] and h % 2 == 0)]

    out = np.zeros(length)

    for multiple, level in partials:
        if frequency * multiple < RATE * 0.45:
            out += level * np.sin(multiple * phase + rng.uniform(0, 2 * np.pi))

    return out * envelope(length, kind, rng)


def colour_for(kind, rng):
    if kind == "bass":
        return {"partials": int(rng.integers(1, 5)), "fall": rng.uniform(1.5, 3.0), "odd": False}
    return {"partials": int(rng.integers(3, 13)), "fall": rng.uniform(0.8, 2.2), "odd": rng.random() < 0.3}


def drums(length, beat, rng):
    out = np.zeros(length)
    half_time = rng.random() < 0.4
    kick_level, snare_level, hat_level = rng.uniform(0.4, 1.0), rng.uniform(0.2, 0.7), rng.uniform(0.05, 0.3)
    hat_step = beat / rng.choice([2, 2, 4, 3])
    kick_at = sorted(set([0.0, 2.0] if not half_time else [0.0]) | {float(x) for x in rng.choice([0.5, 1.5, 2.5, 3.0, 3.5], int(rng.integers(0, 3)), replace=False)})

    def hit(at, sound):
        start = int(at * RATE)
        if start < length:
            end = min(length, start + len(sound))
            out[start:end] += sound[:end - start]

    t = np.arange(int(0.4 * RATE)) / RATE
    kick = np.sin(2 * np.pi * (45 * t + 60 * 0.04 * (1 - np.exp(-t / 0.04)))) * np.exp(-t / rng.uniform(0.08, 0.25))
    snare = rng.standard_normal(len(t)) * np.exp(-t / rng.uniform(0.04, 0.12)) + 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05)
    hat = np.diff(rng.standard_normal(len(t) + 1)) * np.exp(-t / rng.uniform(0.01, 0.05))

    for bar in np.arange(0, length / RATE, 4 * beat):
        for at in kick_at:
            hit(bar + at * beat, kick_level * kick)
        for at in ([2.0] if half_time else [1.0, 3.0]):
            hit(bar + at * beat, snare_level * snare)
        for at in np.arange(0, 4 * beat, hat_step):
            if rng.random() < 0.9:
                hit(bar + at, hat_level * hat)

    return out


def song(number, seed):
    """The audio of song `number`, and its key."""
    rng = np.random.default_rng([seed, number])
    minor = bool(rng.random() < 0.6)
    tonic = int(rng.integers(0, 12))
    scale = MINOR if minor else MAJOR
    a4 = float(np.clip(rng.normal(440, 2.5), 432, 448)) if rng.random() < 0.85 else float(rng.uniform(428, 452))
    beat = 60.0 / rng.uniform(65, 175)
    length = SECONDS * RATE
    progression = PROGRESSIONS[minor][int(rng.integers(0, len(PROGRESSIONS[minor])))]
    beats_a_chord = int(rng.choice([2, 4, 4, 8]))
    raised_fifth = minor and rng.random() < 0.5
    sevenths = rng.random() < 0.35

    def chord(degree):
        """The chord on a degree: its root's pitch class and the pitch classes in it."""
        steps = [degree - 1, degree + 1, degree + 3] + ([degree + 5] if sevenths else [])
        notes = [scale[s % 7] + 12 * (s // 7) for s in steps]
        if raised_fifth and degree == 5:
            notes[1] += 1
        return notes

    chord_kind = str(rng.choice(["keys", "pad", "pluck", "bell"]))
    chord_colour = colour_for(chord_kind, rng)
    chord_style = str(rng.choice(["held", "stabs", "arpeggio"])) if chord_kind != "pad" else "held"
    chord_octave = int(rng.choice([48, 60]))
    bass_kind_808 = rng.random() < 0.5
    bass_colour = colour_for("bass", rng)
    bass_octave = int(rng.choice([24, 36]))
    bass_style = str(rng.choice(["held", "eighths", "syncopated"]))
    lead_kind = str(rng.choice(["lead", "bell", "pluck", "keys"]))
    lead_colour = colour_for(lead_kind, rng)

    parts = {name: np.zeros(length) for name in ("chords", "bass", "lead")}

    def place(part, at, sound):
        start = int(at * RATE)
        if 0 <= start < length:
            end = min(length, start + len(sound))
            parts[part][start:end] += sound[:end - start]

    at, index = 0.0, 0

    while at < SECONDS:
        degree = progression[index % len(progression)]
        notes = chord(degree)
        span = beats_a_chord * beat

        # The chord, in one of its inversions.
        turn = int(rng.integers(0, len(notes)))
        voiced = sorted(tonic + chord_octave + n + (12 if i < turn else 0) for i, n in enumerate(notes))

        if chord_style == "held":
            for midi in voiced:
                place("chords", at, tone(hz(midi, a4), int(span * RATE), chord_kind, chord_colour, rng))
        elif chord_style == "stabs":
            for step in np.arange(0, span, beat / 2):
                if rng.random() < 0.7:
                    for midi in voiced:
                        place("chords", at + step, tone(hz(midi, a4), int(beat / 2 * RATE), chord_kind, chord_colour, rng))
        else:
            for count, step in enumerate(np.arange(0, span, beat / rng.choice([2, 4]))):
                place("chords", at + step, tone(hz(voiced[count % len(voiced)], a4), int(beat * RATE), chord_kind, chord_colour, rng))

        # The bass on the chord's root, sometimes passing through its fifth.
        root = tonic + bass_octave + notes[0] % 12
        slide = rng.uniform(0.5, 3.0) if bass_kind_808 else 0.0

        if bass_style == "held":
            place("bass", at, tone(hz(root, a4), int(span * RATE), "bass", bass_colour, rng, slide))
        elif bass_style == "eighths":
            for step in np.arange(0, span, beat / 2):
                place("bass", at + step, tone(hz(root, a4), int(beat / 2 * RATE), "bass", bass_colour, rng, slide))
        else:
            for step in sorted(rng.choice(np.arange(0, span, beat / 2), max(1, int(span / beat)), replace=False)):
                midi = root + (7 if rng.random() < 0.15 else 0)
                place("bass", at + step, tone(hz(midi, a4), int(beat * rng.choice([0.5, 1, 1.5]) * RATE), "bass", bass_colour, rng, slide))

        # A melody from the scale, leaning on the notes of the chord.
        for step in np.arange(0, span, beat / rng.choice([1, 2, 2, 4])):
            if rng.random() < 0.55:
                pitch = rng.choice(notes) % 12 if rng.random() < 0.6 else scale[int(rng.integers(0, 7))]
                place("lead", at + step, tone(hz(tonic + 72 + pitch - 12 * int(rng.random() < 0.3), a4), int(beat * rng.choice([0.5, 1, 2]) * RATE), lead_kind, lead_colour, rng))

        at += span
        index += 1

    def level(part):
        peak = np.max(np.abs(parts[part]))
        return parts[part] / peak if peak > 0 else parts[part]

    mix = rng.uniform(0.5, 1.0) * level("chords") + rng.uniform(0.3, 1.0) * level("bass")

    if rng.random() < 0.7:
        mix += rng.uniform(0.2, 0.7) * level("lead")
    if rng.random() < 0.8:
        mix += rng.uniform(0.3, 1.0) * drums(length, beat, rng)

    mix = np.tanh(mix * rng.uniform(0.6, 2.0))
    return mix / np.max(np.abs(mix)) * rng.uniform(0.2, 0.95), tonic + (12 if minor else 0)


def write(job):
    number, seed, folder = job
    audio, key = song(number, seed)
    name = f"synth-{number:05d}"

    with wave.open(str(folder / "audio" / f"{name}.wav"), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((audio * 32767).astype("<i2").tobytes())

    return name, key


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--count", type=int, default=800)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=6)
    options = parser.parse_args()

    folder = pathlib.Path(options.folder).expanduser() / "synth"
    (folder / "audio").mkdir(parents=True, exist_ok=True)

    with multiprocessing.Pool(options.jobs) as pool:
        made = pool.map(write, [(number, options.seed, folder) for number in range(options.count)])

    (folder / "keys.tsv").write_text("".join(f"{name}\t{key}\n" for name, key in made))
    print(f"{len(made)} songs in {folder / 'audio'}")


if __name__ == "__main__":
    main()
