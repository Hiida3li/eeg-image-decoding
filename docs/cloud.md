# Running on Modal

Data download, image embedding and model training run on
[Modal](https://modal.com), not on the local machine. The local machine only
holds the repository: it runs git, the pre-commit checks and the `modal run`
commands that start the work.

## What runs where

| Where | What |
|---|---|
| Local machine | git, ruff, mypy, the unit tests, `modal run` |
| Modal, CPU | downloading THINGS-EEG2 from OSF, checking it against `datasets.lock.yaml`; packing the images for the image encoder; scoring trained encoders on the test partition |
| Modal, L4 GPU | CLIP ViT-L/14 image embeddings of the packed images; training the contrastive encoders; generating images from decoded EEG |

The app is defined in [`src/eegdec/cloud.py`](../src/eegdec/cloud.py). Its
container installs the same pinned `requirements/dev.lock` and Python 3.12.16
as the local environment, then this project itself. On Linux the lock adds the
NVIDIA CUDA libraries that torch needs; Modal's GPU machines provide a CUDA 13
driver for them.

Generating images runs in a second container, built from
`requirements/reconstruct.lock`: the same pins plus diffusers and
transformers. Nothing else uses it, so the local environment and the training
container stay as they are.

## The Volume

A private Modal Volume named `eeg-image-decoding` holds everything the
containers produce, laid out as on a local machine:

```text
/data    EEGDEC_DATA_ROOT: things_eeg2/ as described in data.md
/cache   EEGDEC_CACHE_ROOT: model weights and image embeddings
/runs    EEGDEC_RUNS_ROOT: experiment outputs
```

The cache and the runs sit beside the data root rather than inside it, so
`eegdec data verify` checks exactly the dataset files.

The THINGS images on the Volume are a private working copy for this research,
like the copy on a local disk; the Volume is not shared. They can be removed
once they are no longer needed (see below).

## One-time setup

Install the pinned environment (see the README) and connect the Modal client
to the workspace that should run and pay for the work:

```bash
modal token new
```

The browser page asks which workspace the token is for. The token is stored in
`~/.modal.toml`, outside the repository, in a profile named after that
workspace. Tokens are never committed.

One account can belong to several workspaces, and apps, Volumes and their
costs belong to the workspace of the token in use. Check it before the first
run:

```bash
modal token info    # prints "Workspace: <name>"
```

To keep this project on one workspace whatever profile is active elsewhere,
pin the profile in the conda environment:

```bash
conda env config vars set MODAL_PROFILE=<profile> -n eegdec
conda deactivate && conda activate eegdec
```

Each `modal run` also prints a link to the run, and the workspace name is part
of its path.

## Commands

Run from the repository root, because the container is built from files in it:

```bash
modal run -m eegdec.cloud                  # fetch, pack, embed and check, in order
modal run -m eegdec.cloud --task fetch     # or one task: fetch, pack, embed, check
modal run --detach -m eegdec.cloud --task train --subject 8
modal run -m eegdec.cloud --task evaluate --subject 8
modal run -m eegdec.cloud --task curve --subject 8
```

- **fetch** finds each file through OSF's public API by name, downloads only
  the sources with a missing or changed file, and keeps a file only if its
  size and SHA-256 match `datasets.lock.yaml`. Archives must also match the
  SHA-256 that OSF lists for them. It ends with `eegdec data verify` over the
  whole data root.
- **pack** runs `eegdec embed pack` on 8 CPU cores. It reads and checks all
  16,740 images, resizes and crops each as CLIP's preprocessing does, and
  saves each partition's 8-bit pixels as one array under
  `/cache/image_pixels`, about 2.5 GB in all. It prints a line every 1,024
  images read and packed.
- **embed** runs `eegdec embed images --device cuda`. It loads the two packed
  arrays, so the GPU container never reads the image files: a GPU container
  had not got through the 16,540 training images after 35 minutes, while a
  CPU container read and checked all the files in about 80 seconds. The weights are fetched
  once into `/cache` and checked against their pinned SHA-256. Scaling and
  normalization run on the GPU and give exactly the input of CLIP's full
  transform. It prints how long loading, getting the weights and building the
  model took, then a line every 256 images embedded.
- **train** runs `eegdec train contrastive --device cuda` on an L4 for one
  participant (`--subject`) and config (`--config`, a path inside the
  repository, by default `configs/contrastive/mlp.yaml`). The run goes to
  `/runs/contrastive/<config name>/sub-NN`. The Volume is committed after
  every epoch, so a preempted run resumes after its last finished epoch.
- **pretrain** runs `eegdec train pretrain --device cuda` on an L4 with a
  pretraining config (`--config configs/pretrain/masked.yaml`). It reads the
  training EEG of the config's participants, never an image, an image
  embedding or the test partition, and writes `trunk.pt` and `pretrain.json`
  to `/runs/pretrain/<config name>`, once, at the end, so a preempted
  container starts it again from the beginning. A contrastive config with
  `pretrained: <config name>`, such as
  `configs/contrastive/transformer-pretrained.yaml`, then trains from that
  trunk with **train**.
- **evaluate** runs `eegdec evaluate contrastive` on 2 CPU cores. It scores
  a finished run's `best.pt` once on the test partition and writes
  `test.json` into the run folder.
- **curve** runs `eegdec evaluate repetitions` on 2 CPU cores. It scores the
  same encoder with 1, 2, 5, 10, 20, 40 and 80 repetitions averaged, prints
  the curve as a Markdown table and writes `repetitions.json`, with each test
  image's rank, into the run folder.
- **check** prints each embedding table's shape and norms, and how many
  training images have a nearest neighbor of their own concept.
- **ceiling** runs `eegdec reconstruct ceiling --device cuda` on an L4 with
  a reconstruction config (`--config configs/reconstruct/unclip.yaml`). It
  fetches Stable unCLIP once into `/cache` at the config's pinned commit,
  about 6.5 GB, checks on training images that the generator's image encoder
  agrees with the cached embeddings, and generates one image from the true
  embedding of each test image into `/runs/reconstruct/<config name>/ceiling`.
  The Volume is committed after every batch and finished images are kept, so
  a preempted or stopped run continues where it was. It ends by scoring the
  images and writing `reconstruction.json`.
- **reconstruct** runs `eegdec reconstruct decoded --device cuda` the same
  way for one participant (`--subject`), from the test EEG decoded by the
  finished run of the config's encoder, into
  `/runs/reconstruct/<config name>/sub-NN`.
- **grid** runs `eegdec reconstruct grid` on 2 CPU cores: one image,
  `grid.png` in the participant's folder, of test images beside both of their
  reconstructions. It shows THINGS images, so it is for looking at, not for
  publishing; see [`data.md`](data.md).
- **transfer** runs `eegdec evaluate transfer --device cpu` on 2 CPU cores
  for two participants (`--subject` and `--other`) and a contrastive config.
  Each participant's finished encoder is scored on both participants' test
  EEG, as it was trained and with the test participant's own input
  statistics. The reports go to `/runs/transfer/<config name>`.
- **pooled** runs `eegdec train pooled --device cuda` on an L4 for the same
  two participants: one encoder trained on both participants' trials, into
  `/runs/pooled/<config name>/sub-NN_sub-MM`, then scored on each
  participant's test EEG. Training resumes after a preemption, as it does
  for one participant.

The first run also builds the container image, which takes several minutes
because of the CUDA libraries; later runs reuse it.

A plain `modal run` stops the app, and cancels its work, when the terminal
that started it closes, gets Ctrl-C or the computer sleeps. Start long tasks
detached, one task at a time, so they finish regardless; Modal keeps only the
task that is running alive, not the ones after it. Follow the log by app ID
(the `ap-…` part of the "View run at" link):

```bash
modal run --detach -m eegdec.cloud --task pack     # then, once it has finished:
modal run --detach -m eegdec.cloud --task embed
modal app logs <app-id> -f     # follow the log again from any terminal
modal app stop <app-id>        # cancel the run
```

GPU containers can be preempted. Modal then restarts the task from the
beginning with the same input, which costs embed only a few minutes.

## Inspecting and cleaning up

```bash
modal volume ls eeg-image-decoding /data/things_eeg2
modal volume rm -r eeg-image-decoding /data/things_eeg2/image_set
modal volume delete eeg-image-decoding
```

## Cost

A 50-epoch training run of the MLP encoder takes under two minutes of L4
time, about $0.02; scoring a run on the test partition takes seconds of CPU
time, well under $0.01.

Modal bills per second. In November 2026 its pricing page listed an L4 GPU at
$0.000222 per second (about $0.80 per hour), with CPU and memory billed
separately, and $30 of free credits per month on the Starter plan
(<https://modal.com/pricing>).
