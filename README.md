# EEG-to-Image Decoding

Decode what a person saw from their EEG. An EEG encoder is trained to map one
second of brain signal into the image-embedding space of CLIP. The image seen
is then picked among 200 images of concepts the encoder never trained on, and
a diffusion model draws an image from the decoded vector.

Everything runs on THINGS-EEG2 (Gifford et al., 2022) for two of its ten
participants, sub-01 and sub-08, from the 17 occipital and parietal channels
of the official preprocessed files.

**Status:** complete for two participants. Every experiment wrote its
expectations down before it ran; the docs report which were right and which
were wrong.

## Results

Picking the seen image among the 200 test images, from EEG averaged over 80
repetitions. Chance is 0.5% top-1 and 2.5% top-5. Each figure comes from 200
images, so its 95% interval is wide: 19.5% spans 14.6–25.5%.

| Encoder | sub-01 top-1 | sub-01 top-5 | sub-08 top-1 | sub-08 top-5 |
|---|---:|---:|---:|---:|
| MLP | 13.0% | 45.0% | 19.5% | 56.0% |
| NICE-style convolution (TSConv) | 14.5% | 41.0% | 26.0% | 55.5% |
| Transformer over time patches | 11.5% | 35.5% | 14.0% | 35.5% |
| Transformer, pretrained on masked EEG | 13.5% | 34.0% | 16.5% | 43.5% |
| MLP trained on shuffled image pairs (control) | 0.0% | 2.0% | | |

- **Classic baselines** ([details](docs/baselines.md)): on 50 concepts
  (chance 2%), a linear softmax classifier reaches 14% for both participants
  with 4 repetitions averaged. k-nearest neighbors stays close to chance, and
  a two-layer network with backpropagation written by hand does not beat the
  linear classifier.
- **Contrastive decoding** ([details](docs/contrastive.md)): the MLP decodes
  unseen concepts far above chance, and the same network trained on shuffled
  pairs stays at chance, so the scoring does not leak. Averaging more
  repetitions lifts top-5 far more than top-1.
- **Encoders** ([details](docs/encoders.md)): the convolution is ahead of the
  MLP at top-1 for sub-08 (paired test p = 0.04, which does not survive a
  correction for four tests). The Transformer is behind both at top-5.
  Pretraining it on 30 hours of unlabeled EEG learns real structure but makes
  no detectable difference at top-1.
- **Image reconstruction** ([details](docs/reconstruction.md)): Stable unCLIP
  draws an image from the decoded vector; nothing is trained. From true image
  embeddings the result identifies its image in 99.9% of two-way comparisons;
  from EEG in 66.9% (sub-01) and 72.8% (sub-08), against 50% by chance.
- **Across participants** ([details](docs/participants.md)): an encoder
  trained on one participant gets 1.5–5.0% top-1 on the other. One encoder
  trained on both does not help either, and costs the participant who is
  decoded better.

## Limits

- Two participants and one seed per run. Differences between encoders are
  tested on the same 200 test images with paired tests, which can only detect
  large differences.
- The official preprocessing whitens the EEG with a covariance averaged over
  the training and the test partition, so the test EEG (not its labels)
  shaped how the training EEG was scaled.
- Reconstructions are scored in the embedding space the generator was
  trained on: they show the same kind of thing as the image seen, not the
  same picture.

## Repository

| Path | Content |
|---|---|
| `src/eegdec/` | the package: data loading and checks, embeddings, encoders, training, scoring, reconstruction, transfer, the Modal app |
| `foundations/` | the classic baselines and the two-layer network, in NumPy |
| `configs/` | one YAML file per run |
| `tests/` | unit tests; models and data are replaced by small fakes |
| `docs/` | methods, results, the [decisions](docs/decisions.md) and how to [run on Modal](docs/cloud.md) |
| `datasets.lock.yaml` | size and SHA-256 of every data file |

## Setup

Requires conda. Developed on macOS with Apple silicon. The conda environment
provides Python 3.12, pip and uv; uv installs every other package from the
pinned lock file.

```bash
conda env create -f environment.yml
conda activate eegdec
uv pip install -r requirements/dev.lock
uv pip install -e . --no-deps
pytest -q
```

## Data

The repository contains no data. [`docs/data.md`](docs/data.md) lists the files,
their sources and terms of use, and how to download them.
`eegdec data verify` checks them against `datasets.lock.yaml`.
[`docs/things_eeg2_protocol.md`](docs/things_eeg2_protocol.md) describes how the
data were recorded and preprocessed, and what exploring them showed.

The THINGS images are available for research only and may not be
redistributed, so no image, reconstruction or figure that shows one is in this
repository.

## Running

Training and scoring run on [Modal](docs/cloud.md); the docs give the commands
of their runs. For example:

```bash
modal run -m eegdec.cloud --task train --subject 1 --config configs/contrastive/mlp.yaml
modal run -m eegdec.cloud --task evaluate --subject 1 --config configs/contrastive/mlp.yaml
```

## License

The code is under the [MIT License](LICENSE). The EEG data, the THINGS images
and the pretrained models (CLIP, Stable unCLIP) are not part of this
repository and keep their own terms; see [`docs/data.md`](docs/data.md) for
the data.
