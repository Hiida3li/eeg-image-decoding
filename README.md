# EEG-to-Image Decoding

Decode what a person saw from their EEG. An EEG encoder is trained to map brain
signals into the CLIP image-embedding space, which enables category
classification, 200-way zero-shot image retrieval on THINGS-EEG2, and image
reconstruction.

**Status:** work in progress (Stage 0: setup and data exploration).

## Setup

Requires conda. Developed on macOS with Apple silicon. The environment provides
Python 3.12, pip and uv.

```bash
conda env create -f environment.yml
conda activate eegdec
```
