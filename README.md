# ASTX-KS-1

A small neural network that listens to music and names its key and scale: one of the 12 major or 12 minor keys.
It is made to run live: it hears audio a block at a time and keeps a running answer. It has 128,392 weights
(0.5 MB), needs no GPU and no libraries, and gets through two minutes of audio in under a second on one CPU core.

On the standard test for this task (the GiantSteps key set, 604 dance tracks) it is exactly right on 68.5% and
scores 0.750 by the MIREX weighting. That is level with the published convolutional models trained for the same
test, at about a quarter of their size, and behind the best published model, which stands on a pre-trained
transformer 170 times larger. Where it differs from them is what else it was trained for: ten genres of songs,
and above all the loops and beats that producers make, where it names the key of 77 to 92% of loops by makers it
has heard and the right notes (the key or its relative) of 94% of finished songs it has not. The tables, and
what they do and do not show, are under [Results](#results).

This is version 1, frozen on 2026-11-28: the weights here will not change under this name. Its sibling for tempo
is ASTX-BPM-1.

## Contents

- `src/`: the model in plain C++20, with no dependencies: features, network, and the finder that runs them live.
- `weights/key_network.bin`: the weights as the C++ reads them. `key_network.pt` is the same for PyTorch.
- `training/`: the scripts that built the datasets and trained the network.
- `tests/cli.sh`: checks of the command line on tones it makes with ffmpeg (`tests/cli.sh build/astx_ks`).

## Using it

It needs a C++20 compiler, CMake, and `ffmpeg` and `ffprobe` on the PATH to read audio files.

```bash
cmake -B build && cmake --build build
```

```bash
build/astx_ks --check
```

```bash
build/astx_ks --key song.mp3
```

`--check` holds the build's arithmetic to PyTorch's on a made-up input (they agree to about 0.000002).
`--key` prints the key every ten seconds as the file plays and once more at its end, with how sure it is from 0 to 1:

```
song.mp3
  10 s: a minor, 0.46
  20 s: a minor, 0.80
  30 s: a minor, 0.79
```

Any file that ffprobe or ffmpeg cannot read is named on stderr, the rest are still answered, and the exit status is 1.
`--key-features <folder> <file>...` writes each file's features to `<folder>/<name>.f32`; it writes nothing and exits 1
if two files share a name, and exits 1 if a file cannot be read or written, leaving no part-written `.f32`.

In your own program, use `KeyFinder` (`src/KeyFinder.h`): `prepare (sampleRate)`, then `push (samples, count)`
with mono audio as it arrives, and read `estimate()`. Nothing is allocated after `prepare`. In an audio plugin,
run it on a thread of its own, not the audio thread.

## How it works

**Features.** The audio is mixed to mono and resampled to 44,100 Hz. Five times a second, the magnitude spectrum
of 8,192 samples (Hann window) is summed into 144 bands a quarter tone apart, six octaves from C1 (32.7 Hz to
about 2 kHz), and log-compressed (`ln (1 + x)`). Each band is a triangle round its centre, never narrower than one
bin of the spectrum, so that low down, where a quarter tone is finer than the spectrum, a band reads between the
bins. Starting an octave lower than earlier work is deliberate: the bass says a lot about where home is.

**Network.** Six layers of convolutions over bands and frames, then 24 scores for every frame:

| Layer | Maps | Kernel (bands by frames) | Then |
| --- | --- | --- | --- |
| 1 | 16 | 5 by 5 | ReLU |
| 2 | 16 | 5 by 5 | ReLU, bands halved to 72 |
| 3 | 32 | 5 by 5 | ReLU |
| 4 | 32 | 5 by 5 | ReLU, bands halved to 36 |
| 5 | 64 | 3 by 3 | ReLU |
| 6 | 64 | 3 by 3 | ReLU, bands halved to 18 |
| scores | 24 | 18 by 1 | |

The bands are padded with zeros and the frames are not, so a frame's scores depend on that frame and the twenty
before it: four seconds of sound. Batch normalisation follows each convolution in training and is folded into
the weights afterwards.

**Live.** Every layer looks back and never ahead, so frames go in one at a time and each layer keeps only the
few frames its kernel spans: one new frame costs one frame's arithmetic, about 5.7 million multiply-adds, five
times a second. `KeyFinder` averages the frame scores with a memory of about a minute, so a change of key is
followed and a passing chord is not; leaves out frames that are near silence; and changes the key it shows only
when another leads by 0.2 in mean score. The first answer comes about seven seconds in.

**How sure.** The confidence is the shown key's chance with its relative left out (a minor key and its relative
major have the same seven notes, and telling them apart is the hardest part of the task), ramped up over the
first ten seconds.

## Training

Each example is a twenty-second stretch of a song:

- moved to a random key by shifting its bands, from six semitones down to five up, with its label moved to match
  (the features are made with twelve spare bands under and over for this);
- put a little out of tune, by up to a fifth of a semitone;
- at a random loudness (-36 to +3 dB) and spectral tilt (up to 6 dB either way);
- with two stretches of bands and two of frames blanked.

Cross-entropy with label smoothing 0.1 on the scores averaged over the stretch. AdamW, weight decay 0.01,
one-cycle learning rate to 0.004, batch 128, 80 epochs of 300 steps, dropout 0.3 before the scores, mixed
precision. The weights kept are a running average of the training weights, at the epoch that did best on
held-back songs. One run takes about twenty minutes on an RTX 5070.

The features are made by the same C++ that runs the model (`astx_ks --key-features`), so training hears exactly
what use will.

### Data

Good key labels are scarce, so most of the work was in finding music whose key could be trusted.

| Pool | Songs trained on | Share of examples | Key from |
| --- | --- | --- | --- |
| Labelled by people: GiantSteps-MTG dance previews (1,136), GTZAN with Lerch's keys (579), Freesound loops (597) | 2,312 | 22% | annotators |
| Producers' loops, three collections, named by their makers | 1,327 | 15% | the file name |
| Type beats (finished instrumentals) | 66 | 5% | the title |
| Looperman loops, strictly confirmed | 288 | 5% | the uploader, confirmed |
| Lakh MIDI songs, rendered with soundfonts | 63,961 | 20% | the notes |
| Free Music Archive clips | 16,410 | 23% | a committee |
| Generated songs | 721 | 10% | exact |

**People's labels.** GiantSteps-MTG: tracks with one key, at the annotators' confidence 1 or 2. GTZAN: the 837
clips to which Lerch's annotations give a single key. Freesound Loop Dataset: the 886 loops where every annotator
who gave a key and mode agreed, each repeated to thirty seconds.

**Producers' loops.** Loops whose makers put the key in the file name, given for this by the producers who made
them. `training/named_key_songs.py` reads keys in the many ways people write them (`C# Minor`, `cmin`, `Bbm`,
`g_sharp_major`), drops names that give two keys or only a note, and drops a loop when five networks that never
trained on it all confidently hear an unrelated key. These labels are not all alike in worth. One collection of
many makers' loops turned out to be mostly wrong (43 of 182 sat a clean semitone above their names, most likely
pitched up after naming), so only the 58 the networks themselves agreed with were kept. Another, two producers'
catalogues of about 1,100 loops, was clean, and its disagreements with the model were nearly all one thing: a
minor loop heard as its relative major, 248 times. Those were the examples worth most.

**Looperman.** Loops from looperman.com with the key their uploader chose. A model that had never seen them
agreed with the uploaders 41% of the time, against 81% for producers' own packs, so the keys are not trusted
alone: a loop is kept only if five networks each name the uploader's key, are at least 0.8 sure together, and
both of Essentia's key profiles name it too. 288 of 1,527 pass.

**MIDI.** The notes of a MIDI file say more about its key than audio does, but only sometimes beyond doubt. A file
from the Lakh collection is kept only when all of these hold: three ways of reading a key from note durations
(Krumhansl and Kessler's, Temperley's, and Albrecht and Shanahan's profiles, drums left out) agree on the whole
song; at least two of the song's three thirds, read alone, give the same key and none gives a far one; of the
notes under E3 the tonic sounds longest or last (this is what tells a minor key from its relative major); and any
key signature the file states, other than the default, has the key's notes. About one file in three passes. They
are played through two General MIDI soundfonts and the busiest ninety seconds kept. A network that had never
heard a MIDI render agreed with these labels 91.4% of the time.

**Free Music Archive.** 106,412 clips with no keys. Five networks trained from different seeds, and Essentia's
classical key finder with two profiles, each name a key; a clip is labelled only when all five networks agree, are
at least 0.8 sure together, and both Essentia profiles agree too. 16,410 clips pass. Measured on music with known
keys, labels made this way are right 87% of the time on GiantSteps, 96% on GTZAN and 100% on Freesound loops. By
construction these are clips that current methods find easy.

**Generated songs.** Chord progressions with bass, melody and drums, synthesised. They do nothing for real music
within what could be measured; they are there so that the model is right on clean chords in all 24 keys.

## Results

Each song is scored whole: the frame scores averaged over the file, the largest taken. "Right" is tonic and mode
both right. The MIREX score gives 1 for right, 0.5 for a fifth away in the same mode, 0.3 for the relative major
or minor, 0.2 for the parallel, 0 otherwise. "Right notes" is the key or its relative. None of these files were
trained on.

| Test (files) | Right | MIREX | Right notes |
| --- | --- | --- | --- |
| GiantSteps key (604 dance previews) | 68.5% | 0.750 | 75.2% |
| GTZAN, test fifth (172) | 75.6% | 0.810 | 78.5% |
| Freesound loops, test fifth (198) | 62.6% | 0.696 | 67.7% |
| MIDI songs (361) | 93.9% | 0.957 | 95.6% |
| Producers' loops A (99) | 91.9% | 0.949 | 91.9% |
| Producers' loops B (181) | 76.8% | 0.834 | 90.1% |
| Producers' loops C (11) | 90.9% | 0.909 | 90.9% |
| Type beats (14) | 78.6% | 0.857 | 85.7% |
| The author's finished songs (51) | 72.5% | 0.794 | 94.1% |
| Loops by an unseen maker (69, labels doubtful) | 53.6% | 0.646 | 59.4% |

Run live through `KeyFinder`, the answer at the end of the file is a little lower than the whole-song score: on
GiantSteps an earlier set of weights scored 66.1% live against 68.0% whole, because the end of a preview is not
always its clearest part.

### Beside published models, on GiantSteps key

| Model | Year | Trained on | MIREX | Right | Weights | Public weights |
| --- | --- | --- | --- | --- | --- | --- |
| KeyFinder (classical) | | | 59.3 | 45.4 | | yes |
| EDMM (Faraldo et al., classical, dance profiles) | 2016 | | 70.1 | 63.7 | | yes (Essentia) |
| ConvKey (Korzeniowski and Widmer) | 2017 | GiantSteps-MTG | 74.3 | 67.9 | | yes (madmom) |
| AllConv (Korzeniowski and Widmer) | 2018 | GiantSteps-MTG | 74.6 | 67.9 | 462k | yes (madmom) |
| InceptionKeyNet ensemble (Baumann) | 2021 | GiantSteps-MTG, Billboard, private data | 75.5 to 75.7 | not given | 1.7M each | no |
| S-KEY (Kong et al.), self-supervised | 2025 | 1M songs, no labels | 72.1 | not given | | code |
| MERT-95M with a probe | | large public mix | 73.0 | 67.7 | 95M | yes |
| KeyMyna-GS (masked contrastive pre-training) | 2026 | pre-trained transformer and a head | 75.9 | 72.0 | 22M | code |
| **ASTX-KS-1** | 2026 | see above | **75.0** | **68.5** | **128k** | here |

Measured here on the same 604 files: Essentia's `KeyExtractor` with its `bgate` profile 61.3% right (0.695), with
`edma` 57.6% (0.658).

The published figures were read from the papers and have not been reproduced here. No published model reports
80% right on this test.

### What these tables do and do not show

- **On the standard test this model is level with its kind, not ahead.** 68.5% right is within one run's noise
  of the convolutional models of 2017 and 2018 (the test's standard error is about 1.9 points). What it adds is
  size (a quarter of AllConv's weights), running live, and the other kinds of music below.
- **Dance music did not move.** Every run from the first, trained on 1,136 dance tracks, to the last, trained on
  85,000 songs, scored 66 to 70% on GiantSteps. More data, a network up to six times larger, a consistency loss on
  unlabelled music and attention pooling all landed in the same place. This test may be at its ceiling for its
  labels: annotators disagree, and a minor key and its relative major are a matter of convention.
- **Relative major and minor is the main error.** On the author's songs, 94% have the right notes and 72.5% the
  right name: nearly every miss is a minor key called by its relative major.
- **GTZAN in the table above is a fifth of the set (172 clips), after training on the rest.** Published GTZAN
  scores are on all 837 clips with none trained on, so a second run was made with GTZAN left out of training
  altogether, everything else the same: on all 837 clips it is 73.1% right and 0.790 MIREX (right notes 76.8%).
  Set beside S-KEY's 74.4 MIREX and madmom's 67.9 as S-KEY's authors report them, with two cautions. The
  archive's committee labels were made by networks that had trained on GTZAN, so GTZAN's labels reached that
  run at one remove, through other music. And our MIREX score gives half a point for a fifth either way, where
  some scorers count only the fifth above; the 73.1% exactly right is free of that.
- **Trained on none of the test files, but on files of the same kinds**: other clips of GTZAN, other Freesound
  loops, and other loops by the same makers as producers' sets A, B and C. GiantSteps key, the author's songs and
  the unseen maker's loops are a set, a catalogue and a maker it never trained on.
- **The unseen maker's loops score 54%, and the labels are part of why.** Their files hold the loop and then its
  separate parts, 18 are named major and mostly heard as minor on the same notes, and they are one person's
  naming. A loop with no bass under it also says far less about where home is than a song does: there the model
  misses by a fifth more than by anything else.
- **Small sets are noisy.** One file is 7 points on the type beats and 2 on the author's songs. Four runs of
  nearly the same recipe gave 68.6%, 70.6%, 72.5% and 74.5% on the author's songs.

### What moved the scores, and what did not

| Change | Measured on | Before | After |
| --- | --- | --- | --- |
| A trained network in place of a tuned classical key finder | GiantSteps, live | 57.1% | 66.1% |
| 6,083 MIDI songs labelled from their notes | GTZAN | 71.5% | 77.3% |
| 16,410 archive clips labelled by committee | Freesound loops | 56.1% | 60.1% |
| 355 producers' loops named with their keys | loops by the same makers / the author's songs | 80.8 / 68.6% | 91.9 / 74.5% (the second partly luck) |
| 925 more, from two producers' catalogues | those catalogues' held-back loops | about 61% | 76.8% |
| Network shape: shorter or longer in time, deeper, 1.5 to 6 times the weights | GiantSteps | 67 to 68% | 66 to 69% |
| Consistency loss on 87,000 unlabelled clips | GiantSteps / GTZAN / loops | 66.1 / 77.9 / 60.1% | 68.2 / 76.7 / 58.1% |
| Attention pooling over frames | the same | 66.1 / 77.9 / 60.1% | 67.7 / 77.3 / 58.1% |
| Six times more MIDI songs (6,083 to 43,500 and on) | GiantSteps / GTZAN | 68.7 / 75.0% | 68.5 / 76.2% |
| Part-mixes of the MIDI songs (some instruments without the others) | Freesound loops / unseen maker's loops | 60.1 / 58.0% | 62.1 / 47.8% |
| Generated songs | GiantSteps / GTZAN | 68.4 / 74.4% | 68.9 / 72.1% |
| A constant lean towards minor keys | GiantSteps / GTZAN | 66.1 / 77.9% | 68.5 / 73.8% |
| Listening in several keys at once (pitch-shifted copies, averaged) | all | | no change |
| A penalty for naming the relative key (0.5) | the author's songs / GiantSteps | 72.5 / 68.5% | 76.5 / 69.4% |
| The archive relabelled by stronger networks (16,410 to 18,716 clips) | GTZAN | 75.6% | 71.5% |
| Five trained copies folded into one (distillation) | 1,388 real songs, pooled | 983 right | 990 to 993 right |

Every real gain came from adding a kind of music the model had not heard, with labels that could be trusted.
The gain showed on that kind of music and mostly nowhere else. Nothing done to the network or to how it is
trained moved any test by more than one run differs from the next. And the smaller and closer to the target the
data, the more each song was worth: 355 producers' loops did more for producers' music than 16,000 archive clips.

The share of training given to producers' music is a dial, not a gain. At 25% in place of 15%, the author's songs
rise to 78.4% and GiantSteps to 70.0%, and GTZAN falls to 72.1% and Freesound loops to 58.1%. The released weights
are the balanced ones.

The last four rows were the final round before version 1, and they are why it stopped there. Four networks
trained with version 1's recipe from different seeds got 981 to 988 of the same 1,388 songs right, so a change
has to clear that spread to count, and none did: the best, five copies folded into one, got 993 right and was
behind on the held-back songs it was chosen by. Version 1's weights are the first recipe's, unchanged. Its next
gain, if the pattern above holds, will come from another kind of labelled music, not from training.

## Limits

- Major and minor only: no modes, no "no key".
- One key at a time. A change of key is followed within about a minute and a quarter.
- Music tuned a quarter tone off (A = 452 Hz is a fashion in some loops) sits exactly between two keys, and the
  model must pick one.
- It needs a sample rate of at least 11,025 Hz.

## Reproducing it

Each script's header says what it needs and writes. In order: `synth_key_songs.py` (generated songs),
`prepare_loops.sh` (Freesound loops), `midi_key_songs.py` (MIDI songs; it needs `mido`, `fluidsynth` and General
MIDI soundfonts), `essentia_keys.py` and `key_committee.py` (committee labels; they need Essentia),
`named_key_songs.py` (loops named with their keys), `key_dataset.py` (lists every song with its key and part, and
packs the features), then:

```bash
python training/train_key_network.py --songs FEATURES/key_songs.tsv --out RUN --batch 128 --rate 4e-3 --epochs 80 --steps 300 --masks 2 --drop 0.3 --mix train=0.22,train:producer=0.15,train:beats=0.05,train:looperman=0.05,train:midi=0.2,train:gold=0.23,train:synth=0.1
```

`--relative-penalty`, `--teachers` and `--distil` are the final round's experiments (above); version 1 uses
none of them. The run writes `key_network.bin` and `KeyReference.h`: copy them to `weights/` and `src/`, rebuild, and
`astx_ks --check` must pass.

The producers' loops, the type beats and the author's songs are not public, so the released weights cannot be
rebuilt exactly from public data. Everything else can be fetched from its source.

## Sources

- Korzeniowski and Widmer, "End-to-End Musical Key Estimation Using a Convolutional Neural Network", 2017
  (arXiv 1706.02921); "Genre-Agnostic Key Classification with Convolutional Neural Networks", 2018
  (arXiv 1808.05340).
- Baumann, "Deeper Convolutional Neural Networks and Broad Augmentation Policies Improve Performance in Musical
  Key Estimation", ISMIR 2021.
- Kong et al., "STONE", 2024 (arXiv 2407.07408); "S-KEY", 2025 (arXiv 2501.12907).
- "Masked Contrastive Pre-Training Improves Music Audio Key Detection", 2026 (arXiv 2604.10021).
- Knees et al., "Two Data Sets for Tempo Estimation and Key Detection in Electronic Dance Music", ISMIR 2015;
  Faraldo et al., "Key Estimation in Electronic Dance Music", 2016 (GiantSteps-MTG and the dance key profiles).
- Tzanetakis and Cook 2002 (GTZAN); Lerch's `gtzan_key` annotations.
- Ramires et al., "The Freesound Loop Dataset and Annotation Tool", ISMIR 2020.
- Defferrard et al., "FMA: A Dataset for Music Analysis", ISMIR 2017.
- Raffel, "Learning-Based Methods for Comparing Sequences", 2016 (Lakh MIDI).
- Bogdanov et al., "Essentia", 2013 (used to label training data only; it is not part of the model).

## Training data

The network was trained on GiantSteps-MTG, GTZAN with Lerch's key annotations, the Freesound Loop Dataset, Lakh
MIDI songs rendered with soundfonts, Free Music Archive clips (some under non-commercial licences), loops from
looperman.com, private collections of producers' loops and type beats, and generated songs. [Data](#data) says how
much of each was used and where its keys came from.

None of these datasets is redistributed here: this repository holds no audio, only the code that prepared it and
the weights it trained. Fetch each set from its own source, under its own terms.

## Licence

- The code (`src/`, `training/`, `CMakeLists.txt`) is under the MIT licence: [`LICENSE`](LICENSE).
- The weights (`weights/key_network.bin` and `weights/key_network.pt`) are under Creative Commons
  Attribution-NonCommercial 4.0 (CC BY-NC 4.0): [`weights/LICENSE`](weights/LICENSE). Use them, change them and
  share them for any non-commercial purpose, crediting ASTX-KS-1 by Asterix Audio. Asterix Audio uses them in its own
  plugins; for any other commercial use, ask.
