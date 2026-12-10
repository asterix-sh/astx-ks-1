#!/usr/bin/env python3
"""Lists the songs the key network is trained and scored on, from the datasets in one folder, and packs their
features into one file.

    training/key_dataset.py FOLDER [NAME]

Needs NumPy. Writes FOLDER/features/NAME.tsv (NAME is `key_songs` unless given), a line a song: `features file
<tab> key <tab> part <tab> where its features start in the packed file <tab> how many frames`, and
FOLDER/features/NAME.f16, every song's features one after another as 16-bit floats (half the size, and one file
that every training run and every process making examples can share through the system's cache). Give a new
NAME when the songs or their labels have changed and a training run may still be reading the old file: writing
over a file a run has open kills the run. The features are what
`astx_ks --key-features FOLDER/features/<set> <audio>...` wrote; the key is 0 to 11 for C to B major, 12 to 23
for C to B minor, and -1 where none is known; and the part says what the song is for:

    train            people wrote its key down: trained on
    train:midi       its key is known from its notes (training/midi_key_songs.py)
    train:gold       its key is the committee's, with Essentia agreeing (training/key_committee.py)
    train:silver     its key is the committee's, Essentia differing
    train:synth      made up by training/synth_key_songs.py
    unlabelled       no key: trained on only by asking that a clip moved in pitch moves its key as far
    held             held back from training, to choose which weights to keep
    test:<set>       never seen by training or choosing: what the README's figures are scored on

The sets, each a clone of its annotations with its audio beside them (the README says where from):

    mtg-key   GiantSteps-MTG key set: electronic dance music. The songs the annotators were sure of are split 85%
              train and 15% held; the ones they were less sure of are all trained on.
    key       GiantSteps key set, also electronic: all of it is test:giantsteps.
    gtzan     GTZAN with Lerch's keys: ten genres, thirty seconds each. 70% train, 10% held, 20% test:gtzan.
    fsl10k    the Freesound Loop Dataset: producers' loops (melodies, chords, bass lines), the ones whose key and
              mode every annotator who gave one agreed on, each repeated to thirty seconds before its features
              were made (features/loops). 70% train, 10% held, 20% test:loops.
    lakh      MIDI files of real songs whose key is beyond doubt from their notes, played through soundfonts
              (features/midi), and part-mixes of the same songs, some of the instruments without the others
              (features/midi-stems). Every version of a song falls in the same part: 95% train:midi and
              train:stems, 5% test:midi and test:stems. The rest of the Lakh collection (lakh/keys-full.tsv,
              features/midi-full), whose files have no names to split by, is all trained on.
    fma       the Free Music Archive's large set, labelled by committee (FOLDER/fma/labels.tsv): gold, silver or
              unlabelled, as the committee found (features/fma).
    synth     songs made up by training/synth_key_songs.py, whose keys are exact. 90% train:synth, 10% test:synth.
    own       the author's own songs, whose keys they vouch for (FOLDER/own/answers.tsv: `audio file <tab> key <tab>
              bpm`). All of it is test:own: the music the model is for, and never trained on.
    trap-loops  a producer's trap and plug melody loops with the key in the file name
              (FOLDER/trap-loops/answers.tsv, the same form). All of it is test:traploops: a maker the model
              never trains on.
    looperman  loops from looperman.com with the key their uploader chose (FOLDER/looperman/keys.tsv: only the
              ones where five of our networks each name the same key, at least 0.8 sure together, and both of
              Essentia's profiles name it too: the uploaders' keys alone agree with the model 41% of the time,
              against 81% for producers' own packs, so they are not trusted alone).
              Each repeated to thirty seconds (features/looperman). All train:looperman.
    friends-loops  other producers' melody loops, named with their keys by their makers
              (FOLDER/friends-loops/answers.tsv). 80% train:producer, 20% test:friendloops.
    pack-loops  loops from many producers, given for this by their makers, named with their keys; only the ones a committee
              confirms (training/named_key_songs.py --strict), since most of the names proved wrong. 80%
              train:producer, 20% test:packloops.
    telegram-loops  two producers' catalogues of melody loops (about 1,100 with a key in the name), given
              for this by the producers. 85% train:producer, 15% test:telegramloops.
    type-beats  finished beats with the key and tempo in their titles. 80% train:beats, 20% test:beats.

Which part a song falls in comes from its name alone, so it is the same every time.
"""

import hashlib
import json
import pathlib
import re
import sys

import numpy as np

WIDTH = 168

NAMES = ["c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b"]
FLATS = {"db": "c#", "eb": "d#", "gb": "f#", "ab": "g#", "bb": "a#", "cb": "b", "fb": "e"}


def key_index(words):
    if len(words) != 2 or words[1].lower() not in ("major", "minor"):
        return None
    tonic = FLATS.get(words[0].lower(), words[0].lower())
    return NAMES.index(tonic) + (12 if words[1].lower() == "minor" else 0) if tonic in NAMES else None


def share(name):
    """A number from 0 to 1 that depends only on the song's name."""
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) / 0xffffffff


def mtg(folder):
    for line in (folder / "mtg-key/annotations/annotations.txt").read_text().splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) < 3:
            continue
        key, sure, name = key_index(fields[1].split()), fields[2].strip(), f"{fields[0].strip()}.LOFI"
        if key is None or sure not in ("1", "2"):
            continue
        yield f"mtg-key/{name}.f32", key, "train" if sure == "1" or share(name) >= 0.15 else "held"


def giantsteps(folder):
    for path in sorted((folder / "key/annotations/key").glob("*.key")):
        key = key_index(path.read_text().split())
        if key is not None:
            yield f"gs-key/{path.stem}.f32", key, "test:giantsteps"


def gtzan(folder):
    # Lerch counts keys from A: 0 to 11 major, 12 to 23 minor, -1 for none or more than one.
    for path in sorted((folder / "gtzan/keys/gtzan_key/genres").glob("*/*.lerch.txt")):
        number = int(path.read_text().split()[0])
        if number < 0:
            continue
        name = path.name.removesuffix(".lerch.txt")
        at = share(name)
        yield f"gtzan/{name}.f32", (number % 12 + 9) % 12 + (12 if number >= 12 else 0), "test:gtzan" if at < 0.2 else "held" if at < 0.3 else "train"


def loops(folder):
    said = {}
    for path in sorted((folder / "fsl10k/ann/annotations").glob("*/sound-*.json")):
        answer = json.loads(path.read_text())
        if not answer.get("discard"):
            said.setdefault(path.stem.removeprefix("sound-"), set()).add((str(answer.get("key")).lower(), str(answer.get("mode")).lower()))

    for name, answers in sorted(said.items()):
        if len(answers) != 1:
            continue
        tonic, mode = next(iter(answers))
        if tonic in NAMES and mode in ("maj", "min"):
            at = share(name)
            yield f"loops/{name}.f32", NAMES.index(tonic) + (12 if mode == "min" else 0), "test:loops" if at < 0.2 else "held" if at < 0.3 else "train"


def synth(folder):
    for line in (folder / "synth/keys.tsv").read_text().splitlines():
        name, key = line.split("\t")
        yield f"synth/{name}.f32", int(key), "test:synth" if share(name) < 0.1 else "train:synth"


def lakh(folder):
    for line in (folder / "lakh/keys.tsv").read_text().splitlines():
        name, key, file = line.split("\t")
        # "Artist/Song.2.mid" is another version of "Artist/Song.mid".
        song = re.sub(r"(\.\d+)?\.mid$", "", file).lower()
        test = share(song) < 0.05
        yield f"midi/{name}.f32", int(key), "test:midi" if test else "train:midi"

        for path in sorted((folder / "features/midi-stems").glob(f"{name}-s*.f32")):
            yield f"midi-stems/{path.name}", int(key), "test:stems" if test else "train:stems"


def lakhfull(folder):
    # The rest of the Lakh collection: files with no names, so all of it is trained on.
    for line in (folder / "lakh/keys-full.tsv").read_text().splitlines():
        name, key, _ = line.split("\t")
        yield f"midi-full/{name}.f32", int(key), "train:midi"

        for path in sorted((folder / "features/midi-full-stems").glob(f"{name}-s*.f32")):
            yield f"midi-full-stems/{path.name}", int(key), "train:stems"


def fma(folder):
    for line in (folder / "fma/labels.tsv").read_text().splitlines():
        name, key, tier = line.split("\t")[:3]
        yield f"fma/{name}.f32", int(key), "unlabelled" if tier == "none" else f"train:{tier}"


def looperman(folder):
    for line in (folder / "looperman/keys.tsv").read_text().splitlines():
        name, key = line.split("\t")
        yield f"looperman/{name}.f32", int(key), "train:looperman"


# Sets whose makers named each file with its key (training/named_key_songs.py writes their answers.tsv): the part
# trained on, the part scored on, and the share of the set that is scored on.
NAMED = {
    "friends-loops": ("train:producer", "test:friendloops", 0.2),
    "pack-loops": ("train:producer", "test:packloops", 0.2),
    "telegram-loops": ("train:producer", "test:telegramloops", 0.15),
    "type-beats": ("train:beats", "test:beats", 0.2),
    "own": (None, "test:own", 1.0),
    "trap-loops": (None, "test:traploops", 1.0),
}


def named(folder, name):
    trained, tested, share_tested = NAMED[name]
    for line in (folder / name / "answers.tsv").read_text().splitlines():
        file, key, _ = line.split("\t")
        stem = pathlib.Path(file).stem
        yield f"{name}/{stem}.f32", int(key), tested if share(stem) < share_tested else trained


def main():
    folder = pathlib.Path(sys.argv[1]).expanduser()
    name = sys.argv[2] if len(sys.argv) > 2 else "key_songs"
    counts, at = {}, 0
    marks = {"mtg": "mtg-key/annotations", "giantsteps": "key/annotations", "gtzan": "gtzan/keys", "loops": "fsl10k/ann",
             "lakh": "lakh/keys.tsv", "lakhfull": "lakh/keys-full.tsv", "fma": "fma/labels.tsv", "synth": "synth/keys.tsv",
             "looperman": "looperman/keys.tsv"}
    sources = [(songs.__name__, songs(folder)) for songs in (mtg, giantsteps, gtzan, loops, lakh, lakhfull, fma, synth, looperman)
               if (folder / marks[songs.__name__]).exists()]
    sources += [(name, named(folder, name)) for name in NAMED if (folder / name / "answers.tsv").exists()]

    with open(folder / f"features/{name}.tsv", "w") as listing, open(folder / f"features/{name}.f16", "wb") as packed:
        for source, songs in sources:
            for file, key, part in songs:
                path = folder / "features" / file
                if not path.exists():
                    continue
                # A file still being written (its size not a whole number of frames) waits for the next packing.
                if path.stat().st_size % (WIDTH * 4):
                    continue
                rows = np.fromfile(path, dtype=np.float32).reshape(-1, WIDTH)
                if len(rows) <= 60:
                    continue
                packed.write(rows.astype(np.float16).tobytes())
                listing.write(f"{file}\t{key}\t{part}\t{at}\t{len(rows)}\n")
                at += len(rows)
                counts[(source, part)] = counts.get((source, part), 0) + 1

    for (name, part), count in sorted(counts.items()):
        print(f"{name:12s} {part:16s} {count}")
    print(f"{at} frames, {at * WIDTH * 2 / 1e9:.1f} GB packed")


if __name__ == "__main__":
    main()
