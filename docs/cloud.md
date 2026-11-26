# Running on Modal

Data download, image embedding and model training run on
[Modal](https://modal.com), not on the local machine. The local machine only
holds the repository: it runs git, the pre-commit checks and the `modal run`
commands that start the work.

## What runs where

| Where | What |
|---|---|
| Local machine | git, ruff, mypy, the unit tests, `modal run` |
| Modal, CPU | downloading THINGS-EEG2 from OSF, checking it against `datasets.lock.yaml` |
| Modal, L4 GPU | CLIP ViT-L/14 image embeddings |

The app is defined in [`src/eegdec/cloud.py`](../src/eegdec/cloud.py). Its
container installs the same pinned `requirements/dev.lock` and Python 3.12.16
as the local environment, then this project itself. On Linux the lock adds the
NVIDIA CUDA libraries that torch needs; Modal's GPU machines provide a CUDA 13
driver for them.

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
modal run -m eegdec.cloud                  # fetch, embed and check, in order
modal run -m eegdec.cloud --task fetch     # or one task: fetch, embed, check
```

- **fetch** finds each file through OSF's public API by name, downloads only
  the sources with a missing or changed file, and keeps a file only if its
  size and SHA-256 match `datasets.lock.yaml`. Archives must also match the
  SHA-256 that OSF lists for them. It ends with `eegdec data verify` over the
  whole data root.
- **embed** runs `eegdec embed images --device cuda` with 8 CPU cores beside
  the GPU. The weights are fetched once into `/cache` and checked against
  their pinned SHA-256. It prints how long checking the images, getting the
  weights and building the model took, then a progress line every 256
  images.
- **check** prints each embedding table's shape and norms, and how many
  training images have a nearest neighbor of their own concept.

The first run also builds the container image, which takes several minutes
because of the CUDA libraries; later runs reuse it.

A plain `modal run` stops the app, and cancels its work, when the terminal
that started it closes, gets Ctrl-C or the computer sleeps. Start long tasks
detached, one task at a time, so they finish regardless; Modal keeps only the
task that is running alive, not the ones after it. Follow the log by app ID
(the `ap-…` part of the "View run at" link):

```bash
modal run --detach -m eegdec.cloud --task embed
modal app logs <app-id> -f     # follow the log again from any terminal
modal app stop <app-id>        # cancel the run
```

## Inspecting and cleaning up

```bash
modal volume ls eeg-image-decoding /data/things_eeg2
modal volume rm -r eeg-image-decoding /data/things_eeg2/image_set
modal volume delete eeg-image-decoding
```

## Cost

Modal bills per second. In November 2026 its pricing page listed an L4 GPU at
$0.000222 per second (about $0.80 per hour), with CPU and memory billed
separately, and $30 of free credits per month on the Starter plan
(<https://modal.com/pricing>).
