# Contrastive decoding: EEG into CLIP image space

Can an encoder map one person's EEG into the CLIP image-embedding space well
enough to pick out the image they saw, among 200 images of concepts it never
trained on? This document records the method, the results for sub-01 and
sub-08, the control that checks them, what was expected before each run, and
what the numbers do and do not show.

## Task

- **Training partition:** 1,654 concepts, 10 images each, every image seen 4
  times. **Test partition:** 200 other concepts, 1 image each, every image
  seen 80 times. No test concept occurs in training.
- **Decoding is retrieval.** The encoder turns EEG into a vector; the decoded
  image is the one whose CLIP embedding is closest. Top-1 counts the right
  image ranked first, top-5 among the first five. Among 200 candidates,
  chance is 0.5% and 2.5%.

## Targets

The frozen image encoder of CLIP ViT-L/14 (OpenAI weights through OpenCLIP
4.2.2, `ViT-L-14-quickgelu`, pinned by SHA-256) embeds all 16,740 images once
(`eegdec embed images`). Each embedding is scaled to unit length, 768 values.
As a sanity check, 85.4% of the training images have a nearest neighbor of
their own concept in this space.

## Encoder and training

- **Input:** one trial, 17 channels × 100 time points (−200 to 790 ms),
  standardized per channel and time point with the mean and standard
  deviation of the fitting trials.
- **Encoder (MLP):** flatten (1,700 values) → linear to 1,024 → GELU →
  dropout 0.5 → linear to 768 → unit length. About 2.5 million weights.
- **Loss:** the symmetric InfoNCE loss of CLIP. In a batch of 256 trials of
  different images, each EEG vector must pick its own image among the 256
  image vectors, and each image its EEG vector. The temperature that sharpens
  the similarities is learned, starts at 0.07 and is kept at 0.01 or above.
- **Batches:** each epoch shows every fitting trial once, in 4 rounds of one
  trial per image, so an image never meets its own other trial as a wrong
  answer.
- **Optimizer:** AdamW, learning rate 3 × 10⁻⁴, weight decay 0.01 on the
  weight matrices only, 50 epochs, seed 0
  ([`configs/contrastive/mlp.yaml`](../configs/contrastive/mlp.yaml)).

## Validation

200 of the 1,654 training concepts are held out, chosen by hash with seed 0.
Each has 10 images, which gives 10 draws of a 200-way retrieval problem shaped
like the test: one image per concept, each query the EEG averaged over the
image's 4 repetitions. The validation score is the mean over the 10 draws.
The epoch with the best validation top-1 is kept as `best.pt`. The test
partition sets nothing.

## Control

[`configs/contrastive/mlp-shuffled.yaml`](../configs/contrastive/mlp-shuffled.yaml)
trains the same encoder with every fitting image's EEG paired with another
fitting image's vector (one fixed permutation). The encoder can memorize those
pairs but can learn nothing true about images. Validation and test still score
against the real vectors, so both must fall to chance; if they do not, the
scoring leaks.

## Results

Validation, best epoch of 50 (mean of 10 draws of 200-way retrieval):

| Run | Best epoch | Top-1 | Top-5 |
|---|---:|---:|---:|
| sub-01 | 13 | 11.6% | 32.3% |
| sub-08 | 18 | 16.8% | 43.2% |
| sub-01, shuffled targets | 1 | 0.7% | 2.4% |

Test, scored once with the encoder of the best epoch, EEG averaged over all 80
repetitions; 95% Wilson intervals from the 200 test images:

| Run | Top-1 | Top-5 |
|---|---|---|
| sub-01 | 13.0% (9.0–18.4) | 45.0% (38.3–51.9) |
| sub-08 | 19.5% (14.6–25.5) | 56.0% (49.1–62.7) |
| sub-01, shuffled targets | 0.0% (0.0–1.9) | 2.0% (0.8–5.0) |

Each run writes `history.json`, `best.pt`, `last.pt` and `test.json` to
`contrastive/<config>/sub-NN/` under the runs root.

## Expected and observed

| Expectation, written before the run | Observed |
|---|---|
| sub-01 validation: a range written before the run | Above the range; the shuffled control was added to check for a leak |
| Control: validation near chance in every epoch, best at most about 1.2% top-1 and 4% top-5 | Right: 0.1–0.7% top-1 in every epoch, best 0.7% and 2.4% |
| sub-08 validation: top-1 8–18%, top-5 25–45%, best epoch 8–25 | Right: 16.8% and 43.2% at epoch 18 |
| Test top-1: sub-01 14–35%, sub-08 20–45% | Just below both: 13.0% and 19.5% |
| Test top-5: sub-01 35–65%, sub-08 45–75% | Right: 45.0% and 56.0% |
| Control on the test: top-1 0–2%, top-5 0.5–6% | Right: 0.0% and 2.0% |

The test expectations assumed that averaging 80 repetitions instead of 4
would lift top-1 as much as top-5. It did not (next section).

## Findings

1. **The encoder decodes unseen concepts far above chance**, on held-out
   training concepts and on the test partition, for both participants. The
   control stays at chance on both, so the accuracy does not come from a
   leak in the scoring or in how the targets reach the model.
2. **Averaging moves the right image near the top, rarely to the top.** From
   validation (4 repetitions) to the test (80 repetitions), top-5 rose by
   about 13 points for both participants, more than its interval, while
   top-1 rose by only 1–3 points, within the noise. Less noise brings the
   EEG vector into the right neighborhood of CLIP space; telling apart the
   closest images there needs information the encoder does not extract.
3. **Overfitting starts early.** For sub-08, validation top-1 peaked at 16.8%
   (epochs 15 and 18) and fell to 14.1% by epoch 50, while the training loss
   kept falling, from 2.0 to 0.53. Top-5 peaked earlier, at 44.8% in epoch
   14. Keeping the best epoch avoids the decline but selects on validation.
4. **The temperature reaches its floor.** For sub-08 it fell from 0.07 to the
   floor of 0.01 by epoch 30 and stayed there. The clamp binds; a lower floor
   would let the loss sharpen further, most likely overfitting more.
5. **sub-08 decodes better than sub-01** on every measure, as in the classic
   baselines. With 200 test images the top-1 difference is not significant
   (Fisher's exact test, p = 0.10, treating the participants as independent
   although they saw the same images).

## Accuracy against repetitions averaged

Each run's best encoder, scored on the test partition with 1, 2, 5, 10, 20, 40
and all 80 repetitions averaged per query (`eegdec evaluate repetitions`). For
fewer than 80, each image's repetitions are shuffled and cut into disjoint
groups, and a row is the mean over the groups; the groups share their images,
so they are not independent. The last row repeats the test score. Nothing is
chosen on these numbers. Each image's rank with all 80 repetitions averaged is
saved in `repetitions.json`, for paired comparisons between runs.

| Repetitions | Groups | sub-01 top-1 | sub-01 top-5 | sub-08 top-1 | sub-08 top-5 |
|---:|---:|---:|---:|---:|---:|
| 1 | 80 | 4.4% | 15.9% | 7.1% | 21.9% |
| 2 | 40 | 6.5% | 21.3% | 10.9% | 31.1% |
| 5 | 16 | 9.8% | 31.4% | 16.9% | 42.4% |
| 10 | 8 | 12.0% | 35.8% | 19.0% | 48.7% |
| 20 | 4 | 12.7% | 38.5% | 20.1% | 51.4% |
| 40 | 2 | 14.5% | 42.5% | 21.5% | 53.5% |
| 80 | 1 | 13.0% | 45.0% | 19.5% | 56.0% |

From 20 to 80 repetitions, top-1 rose by 0.3 and -0.6 points and top-5 by
6.5 and 4.6 (sub-01, sub-08). Top-1 first reached 90% of its
full-average value at 10 and 10 repetitions, top-5 at
40 and 20.

| Expectation, written before the run | Observed |
|---|---|
| The 80-repetition row equals the test score | Right |
| Accuracy rises with averaging: top-5 at 80 above top-5 at 1, never more than 2 points lower than at the previous count | Right |
| Single repetitions: sub-01 top-1 2–7%, top-5 8–20%; sub-08 top-1 3–9%, top-5 10–25% | Right: 4.4% and 15.9%; 7.1% and 21.9% |
| Top-1 levels off earlier than top-5: its gain from 20 to 80 repetitions is less than half of top-5's, for both participants | Right |

Top-1 levels off earlier than top-5: beyond 20 repetitions, more averaging
mostly moves the right image into the first five rather than to the top,
as the comparison of validation and test suggested. What limits top-1 is
less the noise than what the encoder extracts.

## Caveats

- **Two participants** out of ten, **one seed**, and one setting of every
  hyperparameter; nothing was tuned.
- **Validation leans optimistic:** it is the best of 50 epochs. The test
  figures are single scores with nothing chosen on them.
- **Training and test inputs differ.** The encoder trains on single trials
  and is tested on 80-repetition averages, which after standardization are
  smaller and much less noisy than anything seen in training.
- **Whitening saw the test EEG.** The official preprocessing computed its
  whitening matrix from training and test EEG together (see the
  [protocol card](things_eeg2_protocol.md)); labels were not involved.
- **Not a NICE comparison yet.** NICE's TSConv encoder reached 13.8% top-1 and
  39.5% top-5 averaged over 10 participants (Song et al., 2024). These are two
  participants and a different encoder.

## Open checks

- Training on 4-repetition averages instead of single trials.
- More seeds, and all ten participants.

## Commands

```bash
modal run --detach -m eegdec.cloud --task train --subject 1
modal run -m eegdec.cloud --task evaluate --subject 1
modal run --detach -m eegdec.cloud --task train --subject 1 --config configs/contrastive/mlp-shuffled.yaml
```

See [`cloud.md`](cloud.md) for what each task does and costs.

## References

- Gifford, A. T., Dwivedi, K., Roig, G. and Cichy, R. M. (2022). A large and
  rich EEG dataset for modeling human visual object recognition.
  *NeuroImage* 264, 119754.
- Radford, A. et al. (2021). Learning transferable visual models from natural
  language supervision. *ICML 2021*.
- Song, Y., Liu, B., Li, X., Shi, N., Wang, Y. and Gao, X. (2024). Decoding
  natural images from EEG for object recognition. *ICLR 2024*.
- van den Oord, A., Li, Y. and Vinyals, O. (2018). Representation learning
  with contrastive predictive coding. arXiv:1807.03748.
