# Decisions

Design choices for this project: what was decided, the alternatives that were
considered, and why. Newest entries go at the bottom.

## Python 3.12

- **Decision:** Python 3.12.16 everywhere (local and remote runs).
- **Alternatives:** 3.11; 3.13.
- **Reason:** numpy 2.5 and scipy 1.18 require Python 3.12 or newer, and 3.12 is
  the oldest version they support, which keeps the widest compatibility with
  published research code.

## Environment: conda for the interpreter, uv for packages

- **Decision:** conda (conda-forge only) supplies Python, pip and uv. uv installs
  every other package from `requirements/dev.lock`, compiled with
  `uv pip compile pyproject.toml --extra dev --universal`. Packages are
  installed with `uv pip install`, never `uv pip sync`, which would remove the
  pip and uv that conda installed.
- **Alternatives:** conda for all packages; uv project mode with its own `.venv`.
- **Reason:** one installer and one place for version pins. Direct dependencies
  are pinned in `pyproject.toml`; every sub-dependency is pinned in the lock
  file, and the universal resolution covers macOS and Linux.

## Package layout

- **Decision:** `src/` layout, hatchling build backend, editable install.
- **Alternatives:** flat layout; setuptools.
- **Reason:** with a `src/` layout, tests import the installed package rather
  than files that happen to sit next to them. `tests/test_package.py` fails if
  the install is stale or not editable.

## Pre-commit hooks run the pinned tools

- **Decision:** pre-commit uses local hooks (`language: unsupported`) that run
  the ruff, mypy and pytest installed from the lock file. mypy and pytest
  always check the whole project, not only the files in a commit. A first hook
  stops the commit unless the `eegdec` conda env is active, so tools found
  elsewhere on PATH never run.
- **Alternatives:** the hook repositories' own environments
  (`astral-sh/ruff-pre-commit`, `mirrors-mypy`).
- **Reason:** those environments pin tool versions a second time, which can
  drift from the lock file. Local hooks keep a single source of versions.

## Data, caches and runs stay outside the repository

- **Decision:** data in `~/research_data/eeg_image_decoding` (caches in its
  `cache/` subfolder); runs in `~/research_runs/eeg_image_decoding`.
- **Alternatives:** a git-ignored `data/` folder inside the repository.
- **Reason:** EEG data, THINGS images, embeddings and checkpoints are large and
  the THINGS images may not be redistributed. `.gitignore` and
  `tests/test_repo_hygiene.py` block data files, JPEG images, archives, files
  over 5 MiB and secrets; figures are committed as PNG, SVG or PDF.

## Git workflow

- **Decision:** branch names are `<type>/<topic>` with Conventional Commits
  types (for example `feat/things-eeg2-loader`). Pull requests are squash-merged,
  with the pull request title as the Conventional Commits line; branches are
  deleted after merging. GitHub allows only squash merges.
- **Alternatives:** merge commits; rebase merges.
- **Reason:** one readable, conventional commit per change on `main`.

## Repository wording

- **Decision:** the repository describes the research, not the order in which it
  was built. Comments explain why code is as it is; milestones are named by
  content (for example "NICE reproduction").
- **Alternatives:** numbered milestones in code and history.
- **Reason:** the repository should read like a research project.

## License

- **Decision:** the MIT license, added in December 2026 when the repository
  became public. Until then the repository was private and had none.
- **Alternatives:** Apache 2.0, which adds a patent grant; no license, which
  leaves the code visible but not reusable.
- **Reason:** MIT is short and permits reuse with attribution. It covers the
  code only: the data, the THINGS images and the pretrained models keep their
  own terms.

## NICE reproduction target

- **Decision:** the reproduction target for the NICE baseline is its base
  TSConv model: 13.8% top-1 and 39.5% top-5, 200-way, averaged over 10 subjects
  within subject (Song et al., ICLR 2024, Table 2).
- **Alternatives:** 15.6% / 42.8%, the figure often quoted for NICE.
- **Reason:** 15.6% / 42.8% is NICE-GA, the graph-attention variant, not the
  TSConv encoder we reimplement.

## Paths come from environment variables

- **Decision:** the data, cache and runs folders come from `EEGDEC_DATA_ROOT`,
  `EEGDEC_CACHE_ROOT` (default: `cache/` inside the data root) and
  `EEGDEC_RUNS_ROOT`. YAML configs hold no paths.
- **Alternatives:** paths inside the YAML configs; a git-ignored local config.
- **Reason:** the same configs run unchanged on every machine; only the
  environment differs.

## Channel order of the official preprocessed files

- **Decision:** `configs/data/things_eeg2.yaml` lists the 17 channels in the
  order stored in the files: Pz, P3, P7, O1, Oz, O2, P4, P8, P1, P5, PO7, PO3,
  POz, PO4, PO8, P6, P2.
- **Alternatives:** the order given in the dataset paper (O1, Oz, O2, PO7, …).
- **Reason:** the official preprocessing (`gifale95/eeg_encoding`) selects the
  channels with a regular expression, which keeps the recording order. ATM's
  loader documents this stored order
  (`ncclab-sustech/EEG_Image_decode`, `Retrieval/eegdatasets_joint_subjects.py`),
  and inspecting the files of participant 1 confirmed it. The loader rejects
  any file whose channel names or order differ from the config.

## Dataset checksum manifest

- **Decision:** `datasets.lock.yaml` records the path, size and SHA-256 of every
  file under the data root, except hidden files and the cache.
  `eegdec data manifest` writes it; `eegdec data verify` checks it. Pickled
  files are opened only after verification.
- **Alternatives:** checksums of the downloaded archives; no record.
- **Reason:** browsers may unpack archives on download (Safari does by default),
  so the unpacked files are what the code reads and what must be checked.

## THINGS images are never redistributed

- **Decision:** THINGS images stay outside the repository, and `docs/data.md`
  states their license.
- **Alternatives:** none; the license decides.
- **Reason:** the THINGS license allows research use under fair use; reproducing
  or distributing the images, or modified versions, requires the owners'
  consent.

## Image onsets in the exploration figures

- **Decision:** the data config holds the epoch window in whole milliseconds,
  [−200, 800), and the interval between image onsets, `soa_ms: 200`. The
  figures over time mark every image onset that is a sample of the window:
  −200, 0, 200, 400 and 600 ms. The trial's own image (0 ms) is a solid dark
  line; the other images are dashed gray lines, named on a top axis by their
  place in the sequence (image −1 to image +3). 800 ms gets no mark: the window
  is half-open, and its last sample is at 790 ms.
- **Alternatives:** a hard-coded list of onsets; the window and interval in
  seconds as floats; no marks.
- **Reason:** THINGS-EEG2 showed images in rapid sequences of 20, each image for
  100 ms followed by 100 ms of blank screen (Gifford et al., 2022). Every epoch
  therefore also holds the responses to the neighboring images, and the mean
  response repeats every 200 ms. Whole milliseconds keep the onset arithmetic
  exact. Each sequence began and ended with 750 ms of blank screen, so the
  first image of a sequence has no predecessor and the last ones lack some
  successors: the marks for the other images hold for most trials, not all.

## The encoder's time window is not chosen from the test set

- **Decision:** the EEG time window the encoder reads is chosen from the
  training partition (for example by validation on held-out training images) or
  taken from published settings, and recorded here when chosen. The test-set
  reliability in `docs/things_eeg2_protocol.md`, which places image information
  in roughly 60–500 ms, does not set it.
- **Alternatives:** crop the epochs to 60–500 ms because test-set reliability is
  high there.
- **Reason:** the test partition scores every model. A setting chosen from
  test-set statistics fits the data it is judged on and overstates accuracy.

## Splits come from hashes of the item ids

- **Decision:** a split ranks items by the SHA-256 of "<seed>:<id>" and takes
  those with the smallest keys (`eegdec.data.splits`). Classification within
  the training partition uses 50 training concepts and holds out 2 of each
  concept's 10 images for validation, leaving 8 for fitting.
- **Alternatives:** a seeded permutation of all items; a fixed list of concepts.
- **Reason:** an item's key depends only on the seed and its own id, so adding
  an item displaces at most one chosen item and no global random state is
  involved. Validation images come from the training partition, so settings
  are never tuned on the test images. The concept count follows the project
  guide's suggestion of about 50 concepts.

## Design of the within-training classification

- **Decision:** the classic baselines are compared on 50 training concepts
  (seed 0). Examples average 1, 2 or 4 repetitions; features are the raw
  signal, 50 ms window means or PCA; classifiers are kNN (L2 or correlation
  distance) and a linear softmax. Every setting is chosen by 4-fold
  cross-validation over the fitting images, with all examples of one image in
  one fold, then refitted and scored once on the validation images. The whole
  epoch is used.
- **Alternatives:** tuning on the validation images; one fixed setting per
  model; leave-one-image-out cross-validation; a cropped epoch.
- **Reason:** the validation images stay as untouched as the test images will
  be, so their accuracy is an honest estimate. Keeping an image's repetitions
  in one fold stops a classifier from recognizing the image instead of the
  concept (`tests/test_classify.py` checks this). The epoch is not cropped
  because the time window must not be tuned on held-out data.

## The two-layer network in the classification comparison

- **Decision:** the two-layer network (affine → ReLU → affine, He-initialized
  first layer, L2 penalty on both weight matrices) joins the comparison as a
  fourth classifier. Its hidden width (64 or 256) and L2 penalty (0.001–1) are
  chosen by the same cross-validation as every other setting. It trains with
  the softmax classifier's optimizer settings (learning rate 0.01, momentum
  0.9, batch 64, 30 epochs) and seed. Before the run, "the network beats the
  linear model" was defined as scoring higher than softmax in at least 14 of
  the 18 matching cells.
- **Alternatives:** a learning rate and epoch count tuned for the network;
  early stopping; a fixed number of SGD updates instead of epochs.
- **Reason:** with the same optimizer and seed, a difference between the two
  models comes from the hidden layer, not from how they were trained. Fixing
  the rule before the run keeps the result from being read in the network's
  favor afterwards. A fixed number of epochs gives fits on averaged examples
  fewer updates; `docs/baselines.md` lists this as an open check.

## CLIP ViT-L/14 image embeddings as decoding targets

- **Decision:** the encoder maps EEG onto the frozen image embeddings of CLIP
  ViT-L/14 (OpenAI weights through OpenCLIP, `ViT-L-14-quickgelu`, pinned by
  SHA-256), scaled to unit length: 768 values per image.
- **Alternatives:** a larger CLIP (ViT-H/14); self-supervised image features
  such as DINOv2; text embeddings of the concept names.
- **Reason:** CLIP image embeddings are the usual target in EEG-to-image work,
  so results compare with published ones. ViT-L/14 embeds all 16,740 images in
  minutes on one L4 GPU. Stable unCLIP-L, a diffusion model fine-tuned to
  accept exactly these embeddings, keeps image reconstruction possible without
  training a generator.

## Contrastive training on single trials

- **Decision:** the encoder trains on single trials with CLIP's symmetric
  InfoNCE loss. The temperature is learned from 0.07 and kept at 0.01 or above;
  AdamW decays the weight matrices only.
- **Alternatives:** training on each image's 4-repetition average; regression
  onto the CLIP vectors (mean squared error or cosine); a fixed temperature.
- **Reason:** single trials give four times as many examples, and their noise
  acts as augmentation. Retrieval needs each EEG vector to be closer to its own
  image than to the others, which the contrastive loss optimizes directly;
  regression only asks each vector to be close. The temperature and its bounds
  are CLIP's tested defaults. The cost: validation and test queries are
  averages, less noisy and smaller after standardization than any training
  input (`docs/contrastive.md`, open checks).

## Validation of the contrastive encoder

- **Decision:** 200 whole training concepts are held out by hash (seed 0).
  Validation scores 200-way retrieval in 10 draws, one image per held-out
  concept each, from EEG averaged over the 4 repetitions; the epoch with the
  best mean top-1 is kept.
- **Alternatives:** holding out images of concepts that are also trained on;
  choosing the epoch on the test partition; a fixed number of epochs.
- **Reason:** the test concepts never occur in training, so validation must
  hold out whole concepts too; held-out images of trained concepts would
  measure recognition of known concepts and overstate accuracy. One image per
  concept among 200 matches the test's difficulty.

## A shuffled-target control

- **Decision:** `configs/contrastive/mlp-shuffled.yaml` trains the same
  encoder on permuted image vectors, and its validation and test scores must
  sit at chance. It runs whenever a result looks better than expected.
- **Alternatives:** relying on the unit tests of the split and scoring code.
- **Reason:** the control exercises the whole pipeline on real data and
  catches leaks in scoring or in how targets reach the model that small test
  data can miss. It cannot detect overlap between fitting and validation
  concepts; the holdout tests cover that.

## The test partition is scored once per run

- **Decision:** `eegdec evaluate contrastive` scores a finished run's
  `best.pt` once and writes `test.json`, with the checkpoint's SHA-256.
  Expected ranges are written down before the scoring run, and nothing is
  chosen on the result.
- **Alternatives:** scoring the test partition after every epoch and
  reporting the best.
- **Reason:** a test score chosen among many is a validation score, and
  overstates what the encoder does on new data.

## A NICE-style convolutional encoder, trained like the MLP

- **Decision:** `TSConvEncoder` follows NICE's temporal-spatial convolution
  and projection head, with its kernels rescaled from 250 Hz to the 100 Hz
  data (a 100 ms temporal kernel, mean pooling over 200 ms every 20 ms, 40
  filters, one spatial filter across all channels). It trains with exactly the
  MLP's settings, on single trials.
- **Alternatives:** NICE's own training (averaged repetitions, its optimizer
  and number of epochs) and data (63 channels at 250 Hz); kernels tuned for
  100 Hz.
- **Reason:** holding the training fixed makes the comparison about the
  encoder alone. NICE's published accuracy rests on data this project does
  not use, so the comparison here is with the MLP, not with NICE's number.

## Paired tests between encoders

- **Decision:** two encoders are compared on the same test images with
  McNemar's exact test on top-1 and top-5 hits, from the per-image ranks in
  `repetitions.json`.
- **Alternatives:** comparing the two accuracies and their intervals.
- **Reason:** both encoders rank the same 200 images, so pairing removes each
  image's difficulty from the comparison; it detects differences that
  overlapping intervals hide.

## A Transformer over time patches, with the usual dropout

- **Decision:** `TransformerEncoder` cuts a trial into ten 100 ms patches
  over all channels, embeds them as tokens with learned positions, relates
  them with four pre-norm layers of width 128 and four heads, and averages the
  tokens. It trains like the MLP, but with dropout 0.1.
- **Alternatives:** one token per channel instead of per time window; a
  classification token instead of the average; the MLP's dropout of 0.5.
- **Reason:** time windows are where the image information changes (it peaks
  around 110 ms), so tokens over time let attention relate early and late
  responses. Averaging the tokens has nothing extra to learn. Dropout 0.5 in
  every attention and feed-forward layer would cripple a small Transformer;
  0.1 is the setting it was designed with.

## Masked patch pretraining on both participants' EEG

- **Decision:** the Transformer's trunk is pretrained by hiding half of each
  trial's ten 100 ms patches behind a learned mask token and reconstructing
  their standardized EEG, with the error counted on the hidden patches only,
  on the training EEG of both participants and without images. A
  contrastive run starts from the trunk, with its own standardization and a
  new head, and otherwise trains exactly like the Transformer from scratch.
- **Alternatives:** predicting discrete codes from a learned tokenizer, as
  LaBraM does (Jiang et al., 2024); contrastive pretraining between views of
  a trial; pretraining on other EEG datasets; freezing the trunk during
  contrastive training.
- **Reason:** reconstructing the signal itself needs no tokenizer and no
  other dataset, so the comparison with the Transformer from scratch changes
  one thing, the starting weights. Pooling both participants is what lets
  pretraining see EEG the contrastive run does not: a participant's own
  training trials are the ones it is trained on anyway. The validation
  concepts and the test partition never reach pretraining, and a run refuses
  a trunk that saw any of its validation concepts.

## Reconstruction with a pretrained unCLIP generator

- **Decision:** images are generated by Stable unCLIP, a diffusion model
  already trained to turn CLIP ViT-L/14 image embeddings into images, from
  the vectors decoded by the encoder with the best validation top-1. Nothing
  is trained. Decoded vectors are first moved, dimension by dimension, to the
  statistics of image embeddings measured on the validation concepts, and
  given the length of the generator's own embeddings. The same images
  generated from the true test embeddings, from the same noise, are the
  ceiling. A reconstruction is scored by whether its CLIP embedding
  identifies the image seen.
- **Alternatives:** a diffusion prior trained from EEG embeddings to image
  embeddings, with a low-level image decoded from EEG for layout (Li et al.,
  2024); SDXL with an IP-Adapter as the generator; choosing the encoder with
  the best test accuracy; statistics for the alignment from the test
  predictions themselves, as in Ozcelik and VanRullen (2023).
- **Reason:** the generator was trained on the space the encoders decode
  into, so no new model is trained, and the ceiling separates what the
  generator loses from what the EEG loses. Choosing the encoder on
  validation, and aligning on held-out training concepts, keeps the test
  partition out of every choice. The encoders were trained to identify
  images, not to reproduce them, so the score asks about the image's
  identity, not its pixels.

## Across participants with the two this project holds

- **Decision:** an encoder trained on one participant is scored on the
  other's test EEG, as trained and with the other participant's own input
  statistics. One encoder is also trained on both: a participant's trials
  join the other's as further repetitions of the same images, after each
  participant's EEG is standardized by its own statistics. The configs are
  the ones already trained per participant, with no new setting.
- **Alternatives:** downloading the other eight participants for a
  leave-one-out protocol; a participant-specific input layer in the pooled
  encoder; fine-tuning a transferred encoder on a few trials of the new
  participant.
- **Reason:** transfer needs no training, and pooling as repetitions keeps
  the rule that an image never appears twice in a batch. Nothing is tuned for
  these runs, so the comparison with the encoders already reported is like
  for like. Two participants are enough to see whether an encoder is specific
  to its participant, not to say how well one would do on a new person.
