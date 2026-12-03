# EEG-to-Image Decoding

Decode what a person saw from their EEG. An EEG encoder is trained to map brain
signals into the CLIP image-embedding space, which enables category
classification, 200-way zero-shot image retrieval on THINGS-EEG2, and image
reconstruction.

**Status:** in development. The THINGS-EEG2 data have been checked and explored
for two participants (see the [protocol card](docs/things_eeg2_protocol.md)),
and classic baselines and a two-layer network, written in NumPy, have been
compared on the training data. A contrastive encoder maps EEG into CLIP image
space and has been scored once on the test set.

## Results so far

- **Classic baselines** ([details](docs/baselines.md)): telling 50 THINGS
  concepts apart from one person's EEG, on images held out from the training
  partition (chance 2%). A linear softmax classifier reaches 14% for both
  sub-01 and sub-08 when 4 repetitions are averaged, and stays above chance
  even for single repetitions (6–10%). k-nearest neighbors stays close to
  chance. A two-layer neural network, with backpropagation written by hand,
  does not beat the linear classifier: it is level with it on single
  repetitions and falls behind as averaging leaves fewer examples. These come
  from one split of 100 validation images, so the 95% interval of 14% spans
  8.5–22%.

- **Contrastive decoding** ([details](docs/contrastive.md)): picking the seen
  image among the 200 test images, of concepts never trained on, from EEG
  averaged over 80 repetitions (chance 0.5% top-1, 2.5% top-5). A two-layer
  network trained with CLIP's contrastive loss reaches 13.0% top-1 and 45.0%
  top-5 for sub-01, and 19.5% and 56.0% for sub-08. The same network trained
  on shuffled image pairs stays at chance (0.0% and 2.0%). Each figure comes
  from 200 test images, so the 95% interval of 19.5% spans 14.6–25.5%.

## Setup

Requires conda. Developed on macOS with Apple silicon. The conda environment
provides Python 3.12, pip and uv; uv installs every other package from the
pinned lock file.

```bash
conda env create -f environment.yml
conda activate eegdec
uv pip install -r requirements/dev.lock
uv pip install -e . --no-deps
```

## Data

The repository contains no data. [`docs/data.md`](docs/data.md) lists the files,
their sources and terms of use, and how to download them.
`eegdec data verify` checks them against `datasets.lock.yaml`.
[`docs/things_eeg2_protocol.md`](docs/things_eeg2_protocol.md) describes how the
data were recorded and preprocessed, and what exploring them showed.
