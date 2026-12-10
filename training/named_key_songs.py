#!/usr/bin/env python3
"""Gets a folder of loops or songs whose makers put the key in the file name ready for the key network.

    training/named_key_songs.py SET DSP [--runs RUN...] [--strict] [--jobs 16]

  SET     a folder under the datasets folder holding `audio/` (searched through, any depth)
  DSP     the astx_ks program (this repository's CMakeLists.txt)
  --runs  folders of training runs (their key_network.pt) that have not trained on these files: a committee to
          screen the labels with
  --strict  keep only the files whose name the committee's own answer matches: for a set whose names have
          proved unreliable

Needs ffmpeg, and PyTorch when --runs is given. For every audio file it reads the key and the tempo out of the
name, makes the key network's features (FEATURES/<set name>/<file's stem>.f32, a piece shorter than thirty
seconds repeated to that length first, as a loop is heard in a song) and writes:

    SET/answers.tsv    `file <tab> key <tab> bpm` for the files kept (the key 0 to 11 for C to B major, 12 to 23
                       for C to B minor; bpm 0 where the name gives none)
    SET/rejected.tsv   `file <tab> why` for the rest

Keys it reads, in any case and with spaces, underscores or hyphens between: `C# Minor`, `cmin`, `D_Maj`, `Bbmin`,
`e_major`, `g_sharp_major`, `Abmaj`, and the short `Fm`, `C#m`, `Bbm` (a capital note and a small m; `AM` in a
name that is all capitals). A name with only a note
(`140bpm-F`) or a mode (`E Phrygian`) says too little and is rejected, as is one that names two keys.

With a committee, a label is also rejected when every network names the same other key, at least 0.8 sure
together, and that key is not the label's relative, parallel or a fifth away: a wrong label or a joke, not a
difference of opinion. Labels the committee merely disagrees with are kept: those are the ones worth learning
from.
"""

import argparse
import multiprocessing
import pathlib
import re
import subprocess
import tempfile

NAMES = ["c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b"]
STEPS = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
AUDIO = {".mp3", ".wav", ".flac", ".m4a", ".aif", ".aiff", ".ogg"}

LONG = re.compile(r"(?<![a-z])([a-g])(#|♯|b|♭|[\s_\-]?sharp|[\s_\-]?flat)?[\s_\-]*(major|minor|maj|min)(?![a-z])")
SHORT = re.compile(r"(?<![A-Za-z#])([A-G])(#|b)?m(?![A-Za-z])")
CAPITALS = re.compile(r"(?<![A-Z#])([A-G])(#|B)?M(?![A-Z])")
BEATS = re.compile(r"(?<![\d.])(\d{2,3})\s?bpm|bpm[\s_\-]?(\d{2,3})(?!\d)")
# A number on its own: not part of a word (`x99` in a maker's tag), a pitch (`432hz`) or a detuning (`50c`, `50 cents`).
TEMPO = re.compile(r"(?<![\d.a-z#])(\d{2,3})(?![\d.]|\s?hz|c(?![a-z#])|\s?cents)")


def key_in(name):
    """The key a file name states (0 to 23), or None and why not."""
    found = set()
    # A Cyrillic С looks like the note and is sometimes typed for it.
    name = name.replace("С", "C").replace("с", "c")

    for note, accidental, mode in LONG.findall(name.lower()):
        accidental = accidental.strip(" _-")
        tonic = (STEPS[note] + (1 if accidental in ("#", "♯", "sharp") else -1 if accidental in ("b", "♭", "flat") else 0)) % 12
        found.add(tonic + (12 if mode.startswith("min") else 0))

    if not found:
        # A name all in capitals writes `Am` as `AM`.
        short = SHORT.findall(name) or (CAPITALS.findall(name) if name == name.upper() else [])
        for note, accidental in short:
            found.add((STEPS[note.lower()] + (1 if accidental == "#" else -1 if accidental in ("b", "B") else 0)) % 12 + 12)

    if len(found) == 1:
        return found.pop(), None

    return None, "names two keys" if found else "no key and mode in the name"


def tempo_in(name):
    """The number beside `bpm`, or failing that the first number a tempo is likely to be."""
    # A key written straight before a tempo (`Am140`, `cmin150`) is taken out first, so that the number after it
    # stands on its own.
    name = SHORT.sub(" ", name)
    name = LONG.sub(" ", name.lower())
    beside = [int(a or b) for a, b in BEATS.findall(name)]
    numbers = beside or [int(number) for number in TEMPO.findall(name)]

    for low, high in ((70, 200), (50, 220)):
        for number in numbers:
            if low <= number <= high:
                return number
    return 0


def near(found, key):
    if found == key:
        return True
    if (found >= 12) != (key >= 12):
        return found % 12 == key % 12 or found % 12 == ((key % 12 + 3) % 12 if key >= 12 else (key % 12 + 9) % 12)
    return (found - key) % 12 in (5, 7)


def features(job):
    path, out, dsp = job
    target = pathlib.Path(out) / f"{path.stem}.f32"

    if target.exists() and target.stat().st_size:
        return True

    with tempfile.TemporaryDirectory(dir="/dev/shm") as scratch:
        looped = pathlib.Path(scratch) / f"{path.stem}.wav"
        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
        try:
            length = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                          capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60).stdout or 0)
            # Always through ffmpeg to a mono file under the file's own stem, so the features are named for it
            # whatever its extension; a short piece is repeated to thirty seconds on the way.
            repeat = ["-stream_loop", "-1"] if 0 < length < 30 else []
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *repeat, "-i", str(path), *(["-t", "30"] if repeat else []),
                            "-ac", "1", str(looped)], timeout=300, **quiet)
            subprocess.run([dsp, "--key-features", out, str(looped)], timeout=300, **quiet)
        except (subprocess.TimeoutExpired, ValueError):
            return False

    return target.exists() and target.stat().st_size > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set")
    parser.add_argument("dsp")
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--jobs", type=int, default=16)
    options = parser.parse_args()

    folder = pathlib.Path(options.set).expanduser().resolve()
    out = folder.parent / "features" / folder.name
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(path for path in (folder / "audio").rglob("*") if path.suffix.lower() in AUDIO and not path.name.startswith("."))
    kept, rejected = [], []

    for path in files:
        key, why = key_in(path.stem)
        if key is None:
            rejected.append((path, why))
        else:
            kept.append((path, key, tempo_in(path.stem)))

    with multiprocessing.Pool(options.jobs) as pool:
        made = pool.map(features, [(path, str(out), options.dsp) for path, _, _ in kept])

    rejected += [(path, "could not be read") for (path, _, _), ok in zip(kept, made) if not ok]
    kept = [song for song, ok in zip(kept, made) if ok]

    if options.runs:
        import numpy as np
        import torch
        import key_committee
        import train_key_network as training

        device = "cuda" if torch.cuda.is_available() else "cpu"
        models = key_committee.networks(options.runs, device)
        passed, tally = [], {}

        for path, key, bpm in kept:
            rows = np.fromfile(out / f"{path.stem}.f32", dtype=np.float32).reshape(-1, training.BANDS + 2 * training.MARGIN)
            each = key_committee.chances(models, rows, device)
            if each is None:
                rejected.append((path, "too short"))
                continue
            heard = int(each.mean(0).argmax())
            agreed = all(int(one.argmax()) == heard for one in each)
            how = "same" if heard == key else "near" if near(heard, key) else "other"
            tally[how] = tally.get(how, 0) + 1

            hears = f"{NAMES[heard % 12]} {'minor' if heard >= 12 else 'major'}, {each.mean(0)[heard]:.2f} sure"

            if options.strict and heard != key:
                rejected.append((path, f"the committee hears {hears}"))
            elif agreed and each.mean(0)[heard] >= 0.8 and not near(heard, key):
                rejected.append((path, f"every network hears {hears}"))
            else:
                passed.append((path, key, bpm))

        print("the committee against the names: " + ", ".join(f"{count} {what}" for what, count in sorted(tally.items())))
        kept = passed

    (folder / "answers.tsv").write_text("".join(f"{path.relative_to(folder / 'audio')}\t{key}\t{bpm}\n" for path, key, bpm in kept))
    (folder / "rejected.tsv").write_text("".join(f"{path.relative_to(folder / 'audio')}\t{why}\n" for path, why in rejected))
    print(f"{len(files)} files: {len(kept)} kept ({sum(key >= 12 for _, key, _ in kept)} minor, {sum(key < 12 for _, key, _ in kept)} major), {len(rejected)} rejected")
    for path, why in rejected:
        print(f"  rejected: {path.name[:70]}: {why}")


if __name__ == "__main__":
    main()
