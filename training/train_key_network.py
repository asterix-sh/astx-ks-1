#!/usr/bin/env python3
"""Trains the ASTX-KS-1 key network and packs it for the C++ in src/.

    training/train_key_network.py --songs FOLDER/features/key_songs.tsv [--width 16] [--epochs 120] [--out DIR]

  --songs   the list training/key_dataset.py writes, beside the packed features it names: each song's key, and
            whether it is trained on (and as what: `--mix` says what share of the examples each part gives), held
            back, or only scored on
  --out     where the packed weights and the reference go (default: this repository's own places, see below)

Needs PyTorch and NumPy. The features come from the C++ in src/, so the network hears in training exactly
what it will hear in use. Each training example is a stretch of a song, shifted to a random key by moving
its bands (and its label with them), a little out of tune, at a random loudness and tilt. The network is all
convolutions, ending in 24 scores a frame, and a song's key is the largest of their average. The weights kept are
an average of where training has been, at the epoch that did best on the held-back songs; the test songs take no
part in training or in choosing.

Writes weights/key_network.bin, the weights as src/KeyNetwork reads them (batch norms folded in), and
src/KeyReference.h, its scores for a made-up input, which `astx_ks --check` holds the C++ arithmetic to.
"""

import argparse
import copy
import pathlib
import struct
import time

import numpy as np
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
BANDS, MARGIN = 144, 12
FRAMES_PER_SECOND = 5
# Each layer: maps out as a multiple of the width, its kernel over bands and over frames, and whether the bands are
# halved after it. src/KeyNetwork.h has the table of the shape the C++ is built with; the others are here to be
# tried against it.
SHAPES = {
    "base": [(1, 5, 5, False), (1, 5, 5, True), (2, 5, 5, False), (2, 5, 5, True), (4, 3, 3, False), (4, 3, 3, True)],
    "short": [(1, 5, 3, False), (1, 5, 3, True), (2, 5, 3, False), (2, 5, 3, True), (4, 3, 3, False), (4, 3, 3, True)],
    "long": [(1, 5, 9, False), (1, 5, 9, True), (2, 5, 9, False), (2, 5, 9, True), (4, 3, 5, False), (4, 3, 5, True)],
    "deep": [(1, 5, 5, False), (1, 5, 5, True), (2, 5, 5, False), (2, 5, 5, True), (4, 3, 3, False), (4, 3, 3, True),
             (8, 3, 3, False), (8, 3, 3, True)],
}


def context_of(layers):
    return sum(kt - 1 for _, _, kt, _ in layers)



def load(listing):
    """The packed features, and the songs in each part of the list: part -> [(where it starts, frames, key)]."""
    listing = pathlib.Path(listing)
    packed = np.memmap(listing.with_suffix(".f16"), dtype=np.float16, mode="r").reshape(-1, BANDS + 2 * MARGIN)
    parts = {}
    for line in listing.read_text().splitlines():
        _, key, part, at, frames = line.split("\t")
        parts.setdefault(part, []).append((int(at), int(frames), int(key)))
    return packed, parts


def rows_of(packed, song):
    at, frames, _ = song
    return torch.from_numpy(packed[at:at + frames].astype(np.float32))


class KeyNet(nn.Module):
    def __init__(self, layers, width, drop, drop_maps=0.0, weighing=False):
        super().__init__()
        self.context = context_of(layers)
        self.weighing = weighing
        blocks, maps, bands = [], 1, BANDS
        for multiple, kf, kt, halve in layers:
            blocks += [nn.Conv2d(maps, multiple * width, (kf, kt), padding=(kf // 2, 0)), nn.BatchNorm2d(multiple * width), nn.ReLU()]
            if drop_maps and maps > 1:
                blocks.append(nn.Dropout2d(drop_maps))
            maps = multiple * width
            if halve:
                blocks.append(nn.MaxPool2d((2, 1)))
                bands //= 2
        self.body = nn.Sequential(*blocks)
        self.drop = nn.Dropout(drop)
        # With weighing, a 25th number for each frame: how much its scores are to count in the average.
        self.scores = nn.Conv2d(maps, 25 if weighing else 24, (bands, 1))

    def frames(self, x):
        """[batch, frames, bands] to the scores for each frame that has its context: [batch, frames - context, 24 or
        25]."""
        return self.scores(self.drop(self.body(x.transpose(1, 2).unsqueeze(1)))).squeeze(2).transpose(1, 2)

    def forward(self, x):
        frames = self.frames(x)

        if not self.weighing:
            return frames.mean(1)

        # Each frame counts e to its 25th number, as a running average does.
        return (frames[:, :, :24] * torch.softmax(frames[:, :, 24], 1)[:, :, None]).sum(1)


def view(packed, song, length, masks):
    """A stretch of a song, moved by some semitones and a little out of tune, at a random loudness and tilt: the
    stretch, and how many semitones lower it now sounds."""
    at, frames, _ = song
    start = int(torch.randint(0, max(1, frames - length + 1), (1,)))
    piece = torch.from_numpy(packed[at + start:at + min(frames, start + length)].astype(np.float32))

    if len(piece) < length:
        piece = piece.repeat(-(-length // len(piece)), 1)[:length]

    semitones = int(torch.randint(-6, 6, (1,)))
    offset = min(max(MARGIN + 2 * semitones + float(torch.rand(1)) * 0.8 - 0.4, 0.0), 2 * MARGIN - 1.001)
    low, part = int(offset), offset - int(offset)
    piece = (1 - part) * piece[:, low:low + BANDS] + part * piece[:, low + 1:low + 1 + BANDS]

    gain = 10 ** ((float(torch.rand(1)) * 39 - 36) / 20)
    tilt = (float(torch.rand(1)) * 12 - 6) * torch.linspace(-0.5, 0.5, BANDS)
    piece = torch.log1p(torch.expm1(piece) * gain * 10 ** (tilt / 20))

    # Some stretches of bands, and of frames, blanked: the key has to be heard from what is left.
    for _ in range(masks):
        band, bands = int(torch.randint(0, BANDS, (1,))), int(torch.randint(1, 17, (1,)))
        piece[:, band:band + bands] = 0.0
        frame, frames_blank = int(torch.randint(0, length, (1,))), int(torch.randint(1, 11, (1,)))
        piece[frame:frame + frames_blank] = 0.0

    # The window sits higher by the offset, so what it holds sounds lower by as much.
    return piece, semitones


class Examples(torch.utils.data.Dataset):
    """Examples with their keys: each from a pool picked by its share, and a song picked at random from it."""

    def __init__(self, packed, pools, shares, length, count, masks):
        self.packed, self.length, self.count, self.masks = packed, length, count, masks
        self.pools = [pools[name] for name in shares]
        self.shares = torch.tensor([shares[name] for name in shares], dtype=torch.float)

    def __len__(self):
        return self.count

    def __getitem__(self, _):
        pool = self.pools[int(torch.multinomial(self.shares, 1))]
        song = pool[int(torch.randint(0, len(pool), (1,)))]
        piece, semitones = view(self.packed, song, self.length, self.masks)
        key = song[2]
        return piece, (key % 12 - semitones) % 12 + (12 if key >= 12 else 0)


class Pairs(torch.utils.data.Dataset):
    """Two views of one song with no key: a plain one for the teacher, a harder one for the student, and how many
    semitones the second's key lies above the first's."""

    def __init__(self, packed, songs, length, count, masks):
        self.packed, self.songs, self.length, self.count, self.masks = packed, songs, length, count, masks

    def __len__(self):
        return self.count

    def __getitem__(self, _):
        song = self.songs[int(torch.randint(0, len(self.songs), (1,)))]
        plain, first = view(self.packed, song, self.length, 0)
        harder, second = view(self.packed, song, self.length, self.masks)
        return plain, harder, (first - second) % 12


def moved(chances, semitones):
    """Chances for the 24 keys, each key moved up by its row's semitones: [batch, 24] and [batch]."""
    steps = torch.arange(12, device=chances.device)[None, :]
    index = (steps - semitones[:, None]) % 12
    return torch.cat([chances[:, :12].gather(1, index), chances[:, 12:].gather(1, index)], 1)


def relation(found, right):
    if found == right:
        return 1.0
    if (found >= 12) == (right >= 12) and (found - right) % 12 in (5, 7):
        return 0.5
    if (found >= 12) != (right >= 12):
        if found % 12 == right % 12:
            return 0.2
        if found % 12 == ((right % 12 + 3) % 12 if right >= 12 else (right % 12 + 9) % 12):
            return 0.3
    return 0.0


@torch.no_grad()
def score(model, packed, songs, device):
    """Each song whole, as it is: how often the largest average score is its key, the MIREX score, and how often
    it has the key's notes (the key or its relative, which is as far as many labels of loops can be trusted)."""
    model.eval()
    right = weighted = notes = 0.0
    for song in songs:
        found = int(model(rows_of(packed, song)[None, :, MARGIN:MARGIN + BANDS].to(device)).argmax())
        right += found == song[2]
        weighted += relation(found, song[2])
        notes += relation(found, song[2]) in (1.0, 0.3)
    return right / len(songs), weighted / len(songs), notes / len(songs)


def pack(model):
    """The weights as src/KeyNetwork reads them: each layer's kernels [out][in][frame][band] and biases, batch norm
    folded in, then the scores' [key][map][band] and biases."""
    floats = []
    modules = list(model.body)
    for i, module in enumerate(modules):
        if isinstance(module, nn.Conv2d):
            norm = modules[i + 1]
            scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
            weight = module.weight * scale[:, None, None, None]
            bias = (module.bias - norm.running_mean) * scale + norm.bias
            floats += [weight.permute(0, 1, 3, 2).reshape(-1), bias]
    floats += [model.scores.weight.squeeze(3).reshape(-1), model.scores.bias]
    return torch.cat([f.detach().cpu().float() for f in floats]).numpy()


def reference_input(frames):
    """A made-up input any language can make again: src/main.cpp has the same formula."""
    t = np.arange(frames, dtype=np.float64)[:, None]
    f = np.arange(BANDS, dtype=np.float64)[None, :]
    return (2.0 + 1.5 * np.sin(0.37 * t + 0.11 * f) * np.cos(0.013 * t * f + 0.5) + 0.5 * np.sin(0.9 * f)).astype(np.float32)


def write_reference(model, path, width):
    frames = model.context + 12
    with torch.no_grad():
        scores = model.cpu().eval().frames(torch.from_numpy(reference_input(frames))[None])[0].numpy()
    lines = ["// Written by training/train_key_network.py: the key network's scores for the made-up input in",
             "// src/main.cpp (`referenceFrame`), as PyTorch works them out. Do not edit by hand.", "",
             "#pragma once", "", "namespace astx::reference", "{",
             f"inline constexpr int frames = {frames}, answers = {len(scores)}, width = {width}, outputs = {scores.shape[1]};", "",
             "inline constexpr float scores[answers][outputs] = {"]
    for row in scores:
        lines.append("    { " + ", ".join(f"{v:.6f}f" for v in row) + " },")
    lines += ["};", "}", ""]
    pathlib.Path(path).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--songs", required=True)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seconds", type=int, default=20, help="how long each training example is")
    parser.add_argument("--shape", default="base", choices=sorted(SHAPES))
    parser.add_argument("--weighing", action="store_true", help="the network also says how much each frame's scores count")
    parser.add_argument("--drop", type=float, default=0.2)
    parser.add_argument("--drop-maps", type=float, default=0.0, help="how often a whole map is dropped after a layer")
    parser.add_argument("--masks", type=int, default=0, help="stretches of bands and of frames blanked in each example")
    parser.add_argument("--decay", type=float, default=1e-2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=0, help="processes making examples (leave at 0 on a Mac)")
    parser.add_argument("--steps", type=int, default=300, help="steps in an epoch")
    parser.add_argument("--mix", default="train=1", help="what share of the examples comes from each part, as part=share,...")
    parser.add_argument("--unlabelled", type=float, default=0.0,
                        help="how much the songs with no key count: 0 leaves them out")
    parser.add_argument("--sure", type=float, default=0.0, help="the teacher's chance for a key under which a song with no key is passed over")
    parser.add_argument("--relative-penalty", type=float, default=0.0,
                        help="how much the chance given to the right key's relative counts against a network, beyond plain error")
    parser.add_argument("--teachers", nargs="*", default=[], help="finished runs whose averaged chances the network also learns from")
    parser.add_argument("--distil", type=float, default=0.5, help="how much the teachers count, against the labels, when there are teachers")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default=None)
    options = parser.parse_args()

    torch.manual_seed(options.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    # On a graphics card, half-width arithmetic and its own choice of convolution: about twice as fast, and the
    # weights come out the same to the eye of the held-back songs.
    torch.backends.cudnn.benchmark = True
    quick = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")

    packed, parts = load(options.songs)
    shares = {name: float(share) for name, share in (item.split("=") for item in options.mix.split(","))}
    validation = parts["held"]
    tests = {part.removeprefix("test:"): songs for part, songs in parts.items() if part.startswith("test:")}
    print(", ".join(f"{len(parts[name])} {name} at {share:g}" for name, share in shares.items()) + f"; {len(validation)} held back; "
          + ", ".join(f"{len(songs)} of {name}" for name, songs in tests.items()) + f" to score on; {device}", flush=True)

    model = KeyNet(SHAPES[options.shape], options.width, options.drop, options.drop_maps, options.weighing).to(device)
    print(f"{sum(p.numel() for p in model.parameters() if p.requires_grad)} weights, {model.context} frames of context", flush=True)

    # The weights kept are an average of where training has been lately, which is steadier than where
    # it stands at any one step.
    average = copy.deepcopy(model)
    longest, steps = 0.998, 0

    length = options.seconds * FRAMES_PER_SECOND
    loading = {"batch_size": options.batch, "drop_last": True, "num_workers": options.workers, "persistent_workers": options.workers > 0}
    examples = torch.utils.data.DataLoader(Examples(packed, parts, shares, length, options.steps * options.batch, options.masks), **loading)
    pairs = None

    if options.unlabelled > 0:
        others = parts.get("unlabelled", []) + [song for name in shares for song in parts[name]]
        pairs = torch.utils.data.DataLoader(Pairs(packed, others, length, options.steps * options.batch, options.masks), **loading)

    optimiser = torch.optim.AdamW(model.parameters(), lr=options.rate, weight_decay=options.decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=options.rate, total_steps=options.epochs * options.steps)
    loss_of = nn.CrossEntropyLoss(label_smoothing=0.1)

    # The relative of each key: its commonest mistake, since the two have the same notes.
    keys_24 = torch.arange(24, device=device)
    relative_of = torch.where(keys_24 < 12, (keys_24 + 9) % 12 + 12, (keys_24 % 12 + 3) % 12)

    teachers = []
    for run in options.teachers:
        saved = torch.load(pathlib.Path(run) / "key_network.pt", map_location=device)
        teacher = KeyNet(SHAPES[saved["shape"]], saved["width"], 0.0, 0.0, saved["weighing"]).to(device)
        teacher.load_state_dict(saved["state"])
        teachers.append(teacher.eval())
    best, best_state, started = 0.0, None, time.time()

    for epoch in range(options.epochs):
        model.train()
        total = agreed = 0.0

        for (pieces, keys), pair in zip(examples, pairs if pairs is not None else [None] * options.steps):
            pieces, keys = pieces.to(device), keys.to(device)

            with quick:
                scores = model(pieces).float()

            loss = loss_of(scores, keys)

            if options.relative_penalty > 0:
                loss = loss + options.relative_penalty * torch.softmax(scores, 1).gather(1, relative_of[keys][:, None]).mean()

            if teachers:
                with torch.no_grad(), quick:
                    taught = torch.stack([torch.softmax(teacher(pieces).float(), 1) for teacher in teachers]).mean(0)
                loss = (1 - options.distil) * loss + options.distil * -(taught * torch.log_softmax(scores, 1)).sum(1).mean()

            if pair is not None:
                # A song with no key still says this: moved up n semitones, its key moves up n. The averaged
                # network (the teacher) scores one view; the network in training must give the other view the
                # same chances, moved. It counts for more as the teacher gets better, over the first ten epochs.
                plain, harder, semitones = (item.to(device) for item in pair)

                with torch.no_grad(), quick:
                    average.eval()
                    target = moved(torch.softmax(average(plain).float(), 1), semitones)
                    counted = (target.max(1).values >= options.sure).float()

                with quick:
                    scores = model(harder).float()

                missed = -(target * torch.log_softmax(scores, 1)).sum(1)
                loss = loss + options.unlabelled * min(1.0, steps / (10.0 * options.steps)) * (missed * counted).sum() / counted.sum().clamp(min=1.0)
                agreed += float(counted.mean())

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += float(loss.detach())

            # Early on the average follows closely, so that it is not held to where training started.
            steps += 1
            keep = min(longest, steps / (steps + 10))

            with torch.no_grad():
                for ours, theirs in zip(average.parameters(), model.parameters()):
                    ours.lerp_(theirs, 1 - keep)
                for ours, theirs in zip(average.buffers(), model.buffers()):
                    ours.copy_(theirs)

        if epoch % 5 == 4 or epoch == options.epochs - 1:
            right, weighted, _ = score(average, packed, validation, device)
            # The best on the held-back songs is kept: the songs it is scored on take no part in choosing.
            if weighted >= best:
                best, best_state = weighted, {k: v.detach().clone() for k, v in average.state_dict().items()}
            print(f"epoch {epoch + 1:3d}: loss {total / options.steps:.3f}, held back {right:.1%} right, MIREX {weighted:.3f}"
                  + (f", {agreed / options.steps:.0%} of songs with no key counted" if pairs is not None else "")
                  + f" ({time.time() - started:.0f} s)", flush=True)

    model.load_state_dict(best_state)
    right, weighted, _ = score(model, packed, validation, device)
    print(f"kept: held back {right:.1%} right, MIREX {weighted:.3f}")
    for name, songs in tests.items():
        right, weighted, notes = score(model, packed, songs, device)
        print(f"scored on {name}, each song whole: {right:.1%} right, MIREX {weighted:.3f}, right notes {notes:.1%}")

    out = pathlib.Path(options.out) if options.out else None
    weights = pack(model)

    if out:
        # As PyTorch keeps them too, for trying things on a run afterwards.
        torch.save({"shape": options.shape, "width": options.width, "weighing": options.weighing, "state": best_state}, out / "key_network.pt")

    (out / "key_network.bin" if out else ROOT / "weights/key_network.bin").write_bytes(struct.pack(f"<{len(weights)}f", *weights))
    write_reference(model, out / "KeyReference.h" if out else ROOT / "src/KeyReference.h", options.width)
    print(f"packed {len(weights)} floats")


if __name__ == "__main__":
    main()
