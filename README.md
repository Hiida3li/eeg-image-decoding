# EEG-to-Image Decoding

Decode what a person saw from their EEG. An EEG encoder is trained to map brain
signals into the CLIP image-embedding space, which enables category
classification, 200-way zero-shot image retrieval on THINGS-EEG2, and image
reconstruction.

**Status:** in development: project setup and THINGS-EEG2 data exploration.
No results yet.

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
