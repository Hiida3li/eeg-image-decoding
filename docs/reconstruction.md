# Image reconstruction

The encoders of [`encoders.md`](encoders.md) turn EEG into a vector in CLIP's
image space, and retrieval asks which of 200 known images it is closest to.
Reconstruction asks for more: an image drawn from that vector alone.
`eegdec.reconstruct`, with
[`configs/reconstruct/unclip.yaml`](../configs/reconstruct/unclip.yaml), does
it without training anything.

## Method

1. **Decode.** The test EEG of a participant, averaged over its 80
   repetitions, goes through the best epoch of the `mlp` encoder. It
   has the best validation top-1 for both participants; the test scores did
   not choose it.
2. **Align.** Decoded vectors do not lie where image embeddings do: the
   contrastive loss only asks for the right image to score highest. Each of
   the 768 dimensions is shifted and rescaled from the statistics of decoded
   vectors to those of image embeddings, as Ozcelik and VanRullen (2023) do
   for fMRI. The statistics come from the 2,000 images of the 200 concepts
   held out for validation, which the encoder never trained on, so the test
   partition shapes nothing.
3. **Generate.** Stable unCLIP (Rombach et al., 2022, after Ramesh et al.,
   2022) is a diffusion model trained to turn CLIP ViT-L/14 image embeddings
   back into images. The aligned vector takes the place of an image's
   embedding, at the length the generator's own image encoder gives real
   images, with an empty text prompt.
4. **Score.** Every generated image is embedded with the CLIP teacher and
   compared with the true embeddings of the 200 test images. *Two-way
   identification* is the share of comparisons with one other test image that
   the image seen wins (chance 50%); top-1 and top-5 are retrieval among all
   200.

The same is done from the true embeddings of the test images: the
**ceiling**, what a perfect decoder would give. An image's noise is seeded by
its own id, so its reconstruction from EEG and from its true embedding start
from the same noise and differ by the vector only.

## Settings

| Setting | Value |
|---|---|
| Generator | `sd2-community/stable-diffusion-2-1-unclip-small` at commit `c4fa2c555799` |
| Image size | 768 x 768 pixels |
| Denoising iterations | 20 |
| Guidance scale | 10 |
| Noise level on the conditioning vector | 0 |
| Half precision | yes |
| Length given to conditioning vectors | 18.80 (SD 1.00), from 1,024 training images |
| diffusers, torch | 0.43.0, 2.15.0+cu132 |

Stability AI's own repository for this model is no longer on Hugging Face.
The weights come from a community mirror of it, pinned by commit and loaded
from safetensors files only.

Before anything is generated, the generator's own image encoder embeds the
same 1,024 training images, and the run stops unless it agrees with the
cached embeddings (mean cosine at least 0.98): otherwise the generator would
be conditioned on another space than the one the EEG encoder was trained
into. The mean cosine was 1.0000, the lowest 1.0000.

## Results

Each row identifies the image seen among the 200 test images. Intervals are
95%: a bootstrap over test images for two-way identification, Wilson for
top-1 and top-5.

| What is compared with the true embeddings | Two-way identification | Top-1 | Top-5 |
|---|---|---|---|
| True embeddings (ceiling) | 99.9% (99.9–100.0) | 93.5% (89.2–96.2) | 99.5% (97.2–99.9) |
| sub-01: decoded vectors, no image generated | 92.6% (91.1–94.1) | 13.0% (9.0–18.4) | 45.0% (38.3–51.9) |
| sub-01: aligned vectors, no image generated | 83.2% (80.0–86.2) | 9.5% (6.2–14.4) | 31.0% (25.0–37.7) |
| sub-01: images reconstructed from EEG | 66.9% (63.0–70.9) | 2.5% (1.1–5.7) | 14.0% (9.9–19.5) |
| sub-08: decoded vectors, no image generated | 95.2% (94.2–96.2) | 19.5% (14.6–25.5) | 56.0% (49.1–62.7) |
| sub-08: aligned vectors, no image generated | 85.1% (82.2–87.9) | 16.0% (11.6–21.7) | 38.5% (32.0–45.4) |
| sub-08: images reconstructed from EEG | 72.8% (69.0–76.6) | 5.0% (2.7–9.0) | 17.5% (12.9–23.4) |

Mean cosine to the true embedding of the image seen:

| Participant | Between two different test images | Decoded vector | Aligned vector |
|---|---:|---:|---:|
| sub-01 | 0.545 | 0.138 | 0.613 |
| sub-08 | 0.545 | 0.145 | 0.613 |

| Expectation, written before the runs | Observed |
|---|---|
| The generator keeps what an embedding says: the ceiling's two-way identification is at least 98% | Right |
| Reconstructions from EEG identify the image seen: two-way identification at least 60%, for both participants | Right |
| Generating loses information: the reconstructions' two-way identification is at least 3 points below the aligned vectors', for both participants | Right |
| Alignment moves decoded vectors toward image embeddings: a higher mean cosine to the image seen, for both participants | Right |
| Alignment keeps what the vectors identify: two-way identification within 3 points of the decoded vectors', for both participants | Wrong |
| The participant decoded better is reconstructed better: sub-08 above sub-01 in two-way identification | Right |

From the true embeddings, the generator's images identify their own image
in 99.9% of two-way comparisons and are the best match among all 200
for 93.5%: the generator and the scoring keep what a true embedding says.

From EEG, the reconstructions identify the image seen in
66.9% (sub-01) and 72.8% (sub-08) of two-way comparisons, against 50% by chance,
and are the best match among all 200 for 5 (sub-01) and 10 (sub-08) images.
Generating and embedding again costs 16.3 (sub-01) and 12.3 (sub-08) points of
two-way identification against the vectors the generator was given; the
same path costs true embeddings 0.1 points.

The fifth expectation was wrong: alignment does not keep what the vectors
identify. It raises the mean cosine to the image seen from about 0.14 to
0.61, but two different test images already have a mean cosine of 0.545, so
most of that gain is what all image embeddings share. Two-way identification
falls from 92.6% to 83.2% (sub-01) and from 95.2% to 85.1% (sub-08), and
top-5 from 45.0% to 31.0% and from 56.0% to 38.5%. A likely reason, not
tested here: the encoder was trained so that its own output ranks the right
image first, and shifting and rescaling each dimension changes that ranking.

From decoded vector to reconstructed image, two-way identification falls
from 92.6% to 66.9% (sub-01) and from 95.2% to 72.8% (sub-08): more than the
7 and 5 points the decoded vectors themselves are below perfect. The
reconstructions' scores therefore measure the whole path, alignment and
generator included, not the EEG alone. Whether reconstructions from
unaligned vectors would identify better was not run.

## Limits

- The score and the generator share one model. Identification says a
  reconstruction lands near the right image in CLIP's space: the same kind of
  thing, not the same picture. Nothing here decodes layout or color from
  the EEG separately, so no pixel-level measure is reported.
- The 200 test concepts are disjoint from the training concepts, but
  identification is among those 200 images only, for two participants, with
  one noise sample per image.
- Li et al. (2024) reconstruct from the same dataset with more machinery: a
  diffusion prior from EEG embeddings to image embeddings and a blurry image
  decoded from EEG for layout. Here the decoded vector conditions the
  generator directly, after an alignment that itself loses information.

## Looking at the images

`eegdec reconstruct grid --subject N` writes `grid.png` into the
participant's run folder: 12 test images, chosen by a hash of their ids and
not by how well they came out, each beside its reconstruction from the true
embedding and from EEG. The grid and the reconstructions show THINGS images
and images derived from them, so they stay outside the repository; see
[`data.md`](data.md).

## Running it

```bash
modal run -m eegdec.cloud --task ceiling --config configs/reconstruct/unclip.yaml
modal run -m eegdec.cloud --task reconstruct --subject 1 --config configs/reconstruct/unclip.yaml
modal run -m eegdec.cloud --task reconstruct --subject 8 --config configs/reconstruct/unclip.yaml
modal run -m eegdec.cloud --task grid --subject 1 --config configs/reconstruct/unclip.yaml
```

## References

- Li, D., Wei, C., Li, S., Zou, J., Qin, H. and Liu, Q. (2024). Visual
  decoding and reconstruction via EEG embeddings with guided diffusion.
  *NeurIPS 2024*. arXiv:2403.07721.
- Ozcelik, F. and VanRullen, R. (2023). Natural scene reconstruction from
  fMRI signals using generative latent diffusion. *Scientific Reports* 13,
  15666.
- Ramesh, A., Dhariwal, P., Nichol, A., Chu, C. and Chen, M. (2022).
  Hierarchical text-conditional image generation with CLIP latents.
  arXiv:2204.06125.
- Rombach, R., Blattmann, A., Lorenz, D., Esser, P. and Ommer, B. (2022).
  High-resolution image synthesis with latent diffusion models. *CVPR 2022*,
  10684–10695.
