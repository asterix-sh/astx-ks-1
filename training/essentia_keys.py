#!/usr/bin/env python3
"""Essentia's key for every audio file in a list, as a second opinion beside the key network's.

    training/essentia_keys.py OUT.tsv [--jobs 30] < list of audio files, one a line

Needs Essentia (AGPL: used here to label training data, never shipped with the model). Writes a line a file:
`name <tab> bgate key <tab> edma key`, the name the file's without its extension and each key 0 to 11 for C to B
major, 12 to 23 for C to B minor, or -1 where Essentia could not read the file. bgate and edma are the two of its
key profiles that do best on the GiantSteps set.
"""

import argparse
import multiprocessing
import pathlib
import sys

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def keys(path):
    import essentia
    import essentia.standard as es
    essentia.log.warningActive = False

    try:
        audio = es.MonoLoader(filename=path, sampleRate=44100)()
        found = []
        for profile in ("bgate", "edma"):
            tonic, scale, _ = es.KeyExtractor(profileType=profile)(audio)
            found.append(NAMES.index(FLATS.get(tonic, tonic)) + (12 if scale == "minor" else 0))
    except Exception:
        found = [-1, -1]

    return pathlib.Path(path).stem, found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--jobs", type=int, default=30)
    options = parser.parse_args()
    files = [line.strip() for line in sys.stdin if line.strip()]

    with multiprocessing.Pool(options.jobs) as pool, open(options.out, "w") as out:
        for name, (bgate, edma) in pool.imap_unordered(keys, files, chunksize=8):
            out.write(f"{name}\t{bgate}\t{edma}\n")

    print(f"{len(files)} files into {options.out}")


if __name__ == "__main__":
    main()
