#!/usr/bin/env python3
"""Turns MIDI files of real songs into training songs whose key is known from their notes.

    training/midi_key_songs.py FOLDER DSP [--jobs 28] [--only label]
    training/midi_key_songs.py FOLDER DSP --stems 3
    training/midi_key_songs.py FOLDER DSP --set full --source lakh/lmd_full --not-in lakh/clean_midi

  FOLDER  the datasets folder, holding lakh/clean_midi (the Lakh MIDI collection's clean subset, unpacked) and
          soundfonts/*.sf2 or *.sf3 (General MIDI soundfonts)
  DSP     the astx_ks program (this repository's CMakeLists.txt)
  --only label   stop after writing the keys: no rendering
  --set NAME     another collection beside the first: its keys go to lakh/keys-NAME.tsv and its features to
                 features/midi-NAME (and midi-NAME-stems), and --source says where its files are under FOLDER
  --not-in DIR   leave out files that are byte for byte in DIR too (the whole Lakh collection holds the clean
                 subset again under other names)
  --stems N      for the files already kept (lakh/keys.tsv): N part-mixes of each into FOLDER/features/midi-stems,
                 named <name>-s<number>. A part-mix is some of the song's instruments played without the others:
                 each instrument that is not a bass is in with an even chance (at least one always is), a bass
                 three times in ten, the drums three times in ten. The key is the song's. They are there because
                 a producer's loop is often a melody or some chords with no bass under it, which says far less
                 about where home is than a whole song does, and real music labelled that way is scarce.

Needs mido, and fluidsynth and ffmpeg on the PATH. Writes FOLDER/lakh/keys.tsv, a line for every file kept
(`name <tab> key <tab> the file`, the key 0 to 11 for C to B major and 12 to 23 for C to B minor), and
FOLDER/features/midi/<name>.f32, the key network's features of the busiest ninety seconds of each, played through
one of the soundfonts. The audio itself is not kept: it can be made again.

A file is kept only when its key is beyond reasonable doubt, which most are not:
  - three ways of reading a key from notes agree on the whole song (how long each pitch class sounds, drums left
    out, matched against Krumhansl and Kessler's, Temperley's, and Albrecht and Shanahan's key profiles);
  - at least two of the song's three thirds, read alone, give that key too, and none gives a key far from it
    (so songs that change key go);
  - the bass agrees: of the notes under E3, the key's tonic sounds longest, or is the one the song ends on (this is
    what tells a minor key from its relative major, which have the same notes);
  - and where the file states a key signature other than the default, the signature has that key's notes.
What the rule leaves, and how often it agrees with the signatures that are stated, is printed at the end.
"""

import argparse
import hashlib
import multiprocessing
import pathlib
import random
import subprocess
import tempfile

import mido

NAMES = ["c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b"]
PROFILES = {
    "krumhansl": ((6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
                  (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)),
    "temperley": ((5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0),
                  (5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0)),
    "albrecht": ((0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081),
                 (0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052)),
}
SECONDS = 90
BASS_UNDER = 52
SIGNATURES = {name: i for i, name in enumerate(["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"])}
SIGNATURES.update({"C#": 1, "D#": 3, "Gb": 6, "G#": 8, "A#": 10, "Cb": 11})


def correlation(a, b):
    mean_a, mean_b = sum(a) / 12, sum(b) / 12
    both = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    spread = (sum((x - mean_a) ** 2 for x in a) * sum((y - mean_b) ** 2 for y in b)) ** 0.5
    return both / spread if spread > 0 else 0.0


def key_of(sounding, profile):
    """The key (0 to 23) whose profile best matches how long each pitch class sounds."""
    major, minor = PROFILES[profile]
    scores = [correlation(sounding, [(major, minor)[key // 12][(pitch - key % 12) % 12] for pitch in range(12)]) for key in range(24)]
    return max(range(24), key=scores.__getitem__)


def near(a, b):
    """The same key, its relative, or a fifth away with the same mode: what a passage may lean to without the song
    having changed key."""
    if a == b:
        return True
    if (a >= 12) != (b >= 12):
        return a % 12 == ((b % 12 + 3) % 12 if b >= 12 else (b % 12 + 9) % 12)
    return (a - b) % 12 in (5, 7)


def read(path):
    """The pitched notes as (start, end, pitch) in seconds, and the key signatures the file states."""
    notes, started, signatures, now = [], {}, set(), 0.0

    for message in mido.MidiFile(path):
        now += message.time
        if message.type == "key_signature":
            signatures.add(message.key)
        elif message.type in ("note_on", "note_off") and message.channel != 9:
            at = (message.channel, message.note)
            if message.type == "note_on" and message.velocity > 0:
                started.setdefault(at, now)
            elif at in started:
                notes.append((started.pop(at), now, message.note))

    return notes, signatures


def sounding(notes, start=0.0, end=float("inf")):
    out = [0.0] * 12
    for begins, stops, pitch in notes:
        if begins < end and stops > start:
            # A held pad is not worth more than a few bars of it.
            out[pitch % 12] += min(stops, end, begins + 4.0) - max(begins, start)
    return out


def label(path):
    """(key, why not) for one file: the key when it is beyond doubt, or None and the reason."""
    try:
        notes, signatures = read(path)
    except Exception:
        return None, "unreadable", None

    if len(notes) < 300:
        return None, "few notes", None

    length = max(stops for _, stops, _ in notes)

    if length < 60 or length > 900:
        return None, "length", None

    whole = sounding(notes)
    keys = {key_of(whole, profile) for profile in PROFILES}

    if len(keys) != 1:
        return None, "profiles differ", None

    key = keys.pop()
    thirds = [key_of(sounding(notes, length * i / 3, length * (i + 1) / 3), "albrecht") for i in range(3)]

    if sum(third == key for third in thirds) < 2 or not all(near(third, key) for third in thirds):
        return None, "changes key", None

    bass = [note for note in notes if note[2] < BASS_UNDER]

    if not bass:
        return None, "no bass", None

    deep = sounding(bass)
    last = max(bass, key=lambda note: note[1])[2] % 12

    if max(range(12), key=deep.__getitem__) != key % 12 and last != key % 12:
        return None, "bass differs", None

    # A signature names a major key or its relative minor: either has the key's notes. C major and A minor are what
    # a file says when it says nothing, so they neither confirm nor deny.
    stated = set()
    for signature in signatures:
        minor = signature.endswith("m")
        tonic = SIGNATURES.get(signature[:-1] if minor else signature)
        if tonic is not None:
            stated.add((tonic + 3) % 12 if minor else tonic)

    ours = (key % 12 + 3) % 12 if key >= 12 else key % 12
    informative = stated - {0}

    if len(stated) > 1 or (informative and ours not in informative):
        return None, "signature differs" if len(stated) == 1 else "signatures change", None

    # The ninety seconds with the most notes starting in them.
    best, start = -1, 0.0
    for at in range(0, max(1, int(length) - SECONDS + 1), 5):
        count = sum(at <= begins < at + SECONDS for begins, _, _ in notes)
        if count > best:
            best, start = count, float(at)

    return key, "signature agrees" if informative else "no signature", start


def render(job):
    name, path, start, soundfont, dsp, out = job

    with tempfile.TemporaryDirectory(dir="/dev/shm") as scratch:
        whole, cut = f"{scratch}/whole.wav", f"{scratch}/{name}.wav"
        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
        try:
            subprocess.run(["fluidsynth", "-ni", "-F", whole, "-r", "44100", "-g", "0.5", soundfont, path], timeout=300, **quiet)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(SECONDS), "-i", whole, "-ac", "1", cut], timeout=120, **quiet)
            subprocess.run([dsp, "--key-features", out, cut], timeout=120, **quiet)
        except subprocess.TimeoutExpired:
            return False

    return pathlib.Path(out, f"{name}.f32").exists()


def part_mix(job):
    """One part-mix of a song: which instruments are in is drawn from its name and number, so it is the same
    every time."""
    name, path, variant, soundfont, dsp, out = job
    rng = random.Random(f"{name}-{variant}")

    try:
        source = mido.MidiFile(path)
        onsets, programs, now = {}, {}, 0.0

        for message in source:
            now += message.time
            if message.type == "program_change":
                programs[message.channel] = message.program
            elif message.type == "note_on" and message.velocity > 0:
                onsets.setdefault(message.channel, []).append((now, message.note))
    except Exception:
        return False

    def is_bass(channel):
        # A General MIDI bass, or anything that mostly plays under A2.
        notes = onsets[channel]
        return 32 <= programs.get(channel, 0) <= 39 or sum(pitch for _, pitch in notes) / len(notes) < 45

    pitched = [channel for channel in sorted(onsets) if channel != 9 and len(onsets[channel]) >= 20]
    others = [channel for channel in pitched if not is_bass(channel)]

    if not pitched:
        return False

    keep = {channel for channel in others if rng.random() < 0.5} or {rng.choice(others or pitched)}
    keep |= {channel for channel in pitched if is_bass(channel) and rng.random() < 0.3}

    if 9 in onsets and rng.random() < 0.3:
        keep.add(9)

    # The ninety seconds in which the instruments kept play most.
    times = sorted(at for channel in keep if channel != 9 for at, _ in onsets[channel])
    best, start = -1, 0.0

    for at in range(0, max(1, int(times[-1]) - SECONDS + 1), 5):
        count = sum(at <= time < at + SECONDS for time in times)
        if count > best:
            best, start = count, float(at)

    if best < 40:
        return False

    # The same file with the other instruments' notes taken out, the time they took passed on to what follows.
    parts = mido.MidiFile(ticks_per_beat=source.ticks_per_beat, type=source.type)

    for track in source.tracks:
        kept, waited = mido.MidiTrack(), 0
        for message in track:
            if message.type in ("note_on", "note_off") and message.channel not in keep:
                waited += message.time
            else:
                kept.append(message.copy(time=message.time + waited))
                waited = 0
        parts.tracks.append(kept)

    with tempfile.TemporaryDirectory(dir="/dev/shm") as scratch:
        midi, whole, cut = f"{scratch}/parts.mid", f"{scratch}/whole.wav", f"{scratch}/{name}-s{variant}.wav"
        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
        try:
            parts.save(midi)
            subprocess.run(["fluidsynth", "-ni", "-F", whole, "-r", "44100", "-g", "0.5", soundfont, midi], timeout=300, **quiet)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(SECONDS), "-i", whole, "-ac", "1", cut], timeout=120, **quiet)
            subprocess.run([dsp, "--key-features", out, cut], timeout=120, **quiet)
        except Exception:
            return False

    return pathlib.Path(out, f"{name}-s{variant}.f32").exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("dsp")
    parser.add_argument("--jobs", type=int, default=28)
    parser.add_argument("--only", choices=["label"])
    parser.add_argument("--stems", type=int, default=0)
    parser.add_argument("--set", default="")
    parser.add_argument("--source", default="lakh/clean_midi")
    parser.add_argument("--not-in", default=None)
    options = parser.parse_args()

    folder = pathlib.Path(options.folder).expanduser().resolve()
    source = folder / options.source
    tail = f"-{options.set}" if options.set else ""
    keys_file = folder / f"lakh/keys{tail}.tsv"
    files = sorted(source.rglob("*.mid"))

    if options.not_in:
        seen = {hashlib.md5(path.read_bytes()).hexdigest() for path in (folder / options.not_in).rglob("*.mid")}
        files = [path for path in files if hashlib.md5(path.read_bytes()).hexdigest() not in seen]
    soundfonts = sorted(str(p) for p in (folder / "soundfonts").iterdir() if p.suffix in (".sf2", ".sf3"))

    if options.stems:
        out = str(folder / f"features/midi{tail}-stems")
        pathlib.Path(out).mkdir(parents=True, exist_ok=True)
        jobs = []

        for line in keys_file.read_text().splitlines():
            name, _, file = line.split("\t")
            for variant in range(1, options.stems + 1):
                jobs.append((name, str(source / file), variant,
                             soundfonts[(int(name[-4:], 16) + variant) % len(soundfonts)], options.dsp, out))

        with multiprocessing.Pool(options.jobs) as pool:
            made = pool.map(part_mix, jobs, chunksize=4)

        print(f"{sum(made)} of {len(jobs)} part-mixes rendered into {out}")
        return

    with multiprocessing.Pool(options.jobs) as pool:
        labels = pool.map(label, [str(f) for f in files], chunksize=16)

    reasons, kept = {}, []

    for file, (key, reason, start) in zip(files, labels):
        reasons[reason] = reasons.get(reason, 0) + 1
        if key is not None:
            name = "midi-" + hashlib.sha1(str(file.relative_to(folder)).encode()).hexdigest()[:10]
            kept.append((name, key, file, start))

    keys_file.write_text("".join(f"{name}\t{key}\t{file.relative_to(source)}\n" for name, key, file, _ in kept))
    print(f"{len(files)} files, {len(kept)} kept")
    for reason, count in sorted(reasons.items(), key=lambda r: -r[1]):
        print(f"  {count:6d}  {reason}")

    agree, differ = reasons.get("signature agrees", 0), reasons.get("signature differs", 0)
    if agree + differ:
        print(f"where a file states a key other than the default, the notes' key has its notes {agree / (agree + differ):.1%} of the time")
    print(f"keys kept: {sum(key < 12 for _, key, _, _ in kept)} major, {sum(key >= 12 for _, key, _, _ in kept)} minor")

    if options.only == "label":
        return

    out = str(folder / f"features/midi{tail}")
    pathlib.Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(name, str(file), start, soundfonts[int(name[-4:], 16) % len(soundfonts)], options.dsp, out) for name, _, file, start in kept]

    with multiprocessing.Pool(options.jobs) as pool:
        made = pool.map(render, jobs, chunksize=4)

    print(f"{sum(made)} of {len(jobs)} rendered into {out}")


if __name__ == "__main__":
    main()
