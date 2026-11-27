#!/usr/bin/env python3
"""Labels songs with a key by committee, and says how far each kind of label can be trusted.

    training/key_committee.py --runs RUN... --features FOLDER --essentia FILE.tsv --out LABELS.tsv
    training/key_committee.py --runs RUN... --songs key_songs.tsv --part test:gtzan --essentia FILE.tsv

  --runs      folders of training/train_key_network.py runs (their key_network.pt): the same network trained from
              different seeds
  --features  the songs to label: every .f32 in the folder (as astx_ks --key-features writes them)
  --essentia  what training/essentia_keys.py said of the same songs
  --out       a line a song: `name <tab> key <tab> tier <tab> how sure`, the key -1 and the tier `none` where
              the committee does not agree
  --songs, --part   instead of labelling: songs whose key is known (a part of training/key_dataset.py's list), to
              print how often each tier is right on them

The committee is the networks and Essentia's two best key profiles, which is a different kind of method and makes
different mistakes. Each network scores a song whole; their chances are averaged. The tiers:

    gold    every network names the same key, their averaged chance for it is at least --sure, and both of
            Essentia's profiles name it too
    silver  every network names it and the chance is at least --sure, but Essentia differs
    none    anything else
"""

import argparse
import pathlib

import numpy as np
import torch

import train_key_network as training


def networks(runs, device):
    out = []
    for run in runs:
        saved = torch.load(pathlib.Path(run) / "key_network.pt", map_location=device)
        model = training.KeyNet(training.SHAPES[saved["shape"]], saved["width"], 0.0, weighing=saved.get("weighing", False)).to(device)
        model.load_state_dict(saved["state"])
        out.append(model.eval())
    return out


@torch.no_grad()
def chances(models, rows, device):
    """Each network's chances for the 24 keys, for one song's features (with or without the spare bands)."""
    if rows.shape[1] != training.BANDS:
        rows = rows[:, training.MARGIN:training.MARGIN + training.BANDS]
    if len(rows) <= models[0].context:
        return None
    x = torch.from_numpy(np.ascontiguousarray(rows))[None].to(device)
    return torch.stack([torch.softmax(model(x)[0], 0) for model in models]).cpu().numpy()


def verdict(each, essentia, sure):
    """(key, tier, how sure) from the networks' chances and Essentia's two keys."""
    together = each.mean(0)
    key = int(together.argmax())
    agreed = all(int(one.argmax()) == key for one in each)
    if not agreed or together[key] < sure:
        return -1, "none", float(together[key])
    return key, "gold" if essentia is not None and essentia[0] == key and essentia[1] == key else "silver", float(together[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--features")
    parser.add_argument("--songs")
    parser.add_argument("--part")
    parser.add_argument("--essentia", required=True)
    parser.add_argument("--out")
    parser.add_argument("--sure", type=float, default=0.8)
    options = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = networks(options.runs, device)
    essentia = {}
    for line in pathlib.Path(options.essentia).read_text().splitlines():
        name, bgate, edma = line.split("\t")
        essentia[name] = (int(bgate), int(edma))

    def rows_of(path):
        return np.fromfile(path, dtype=np.float32).reshape(-1, training.BANDS + 2 * training.MARGIN)

    if options.songs:
        listing = pathlib.Path(options.songs)
        tally = {}
        for line in listing.read_text().splitlines():
            file, key, part = line.split("\t")[:3]
            if part != options.part:
                continue
            each = chances(models, rows_of(listing.parent / file), device)
            if each is None:
                continue
            for sure in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                found, tier, _ = verdict(each, essentia.get(pathlib.Path(file).stem), sure)
                count = tally.setdefault((sure, tier), [0, 0])
                count[0] += 1
                count[1] += found == int(key)
            count = tally.setdefault(("networks alone", ""), [0, 0])
            count[0] += 1
            count[1] += int(each.mean(0).argmax()) == int(key)

        total = tally[("networks alone", "")][0]
        print(f"{options.part}: {total} songs; the networks together alone {tally[('networks alone', '')][1] / total:.1%} right")
        for sure in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            words = []
            for tier in ("gold", "silver"):
                count, right = tally.get((sure, tier), [0, 0])
                words.append(f"{tier} {count / total:.0%} of songs, {right / count:.1%} right" if count else f"{tier} none")
            print(f"  sure at {sure}: " + "; ".join(words))
        return

    files = sorted(pathlib.Path(options.features).glob("*.f32"))
    counts = {}
    with open(options.out, "w") as out:
        for path in files:
            each = chances(models, rows_of(path), device)
            key, tier, how = (-1, "none", 0.0) if each is None else verdict(each, essentia.get(path.stem), options.sure)
            counts[tier] = counts.get(tier, 0) + 1
            out.write(f"{path.stem}\t{key}\t{tier}\t{how:.3f}\n")
    print(f"{len(files)} songs: " + ", ".join(f"{count} {tier}" for tier, count in sorted(counts.items())))


if __name__ == "__main__":
    main()
