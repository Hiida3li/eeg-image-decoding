# EEG-to-Image Decoding

Decode what a person saw from their EEG. An EEG encoder is trained to map brain
signals into the CLIP image-embedding space, which enables category
classification, 200-way zero-shot image retrieval on THINGS-EEG2, and image
reconstruction.

**Status:** in development. The THINGS-EEG2 data have been checked and explored
for two participants (see the [protocol card](docs/things_eeg2_protocol.md)).
No decoding results yet.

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
