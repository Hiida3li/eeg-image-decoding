# Encoders: an MLP against a NICE-style convolution

Does the architecture of the EEG encoder matter, with everything else held
fixed? This document compares encoders trained into CLIP image space exactly
like the MLP of [`contrastive.md`](contrastive.md): the same single trials,
loss, optimizer, batch size, 50 epochs, seed, held-out concepts and once-only
test. Only the encoder differs.

## The temporal-spatial convolution (TSConv)

NICE's encoder (Song et al., 2024), in `eegdec.encoders.TSConvEncoder`, with
[`configs/contrastive/tsconv.yaml`](../configs/contrastive/tsconv.yaml):

1. Standardize every channel and time point, as for the MLP.
2. A temporal convolution: 40 filters of 10 samples (100 ms) along time.
3. Average pooling over 20 samples (200 ms) every 2 (20 ms), then batch
   normalization and ELU.
4. A spatial convolution: 40 filters, each spanning all 17 channels, then
   batch normalization, ELU and dropout 0.5.
5. A 1 × 1 convolution and a flatten: 40 filters × 36 time points = 1,440
   features, as in NICE.
6. NICE's projection head: a linear layer to 768, a residual block (GELU,
   linear, dropout 0.5) and layer normalization; then unit length.

About 1.7 million weights, against 2.5 million for the MLP. NICE's kernels of
25 and 51 samples with stride 5 at 250 Hz are rescaled to about the same
durations at 100 Hz.

**Not a reproduction of NICE.** NICE used all 63 channels at 250 Hz from 0 to
1,000 ms, whitened with training data only, and averaged the training
repetitions; it reached 13.8% top-1 and 39.5% top-5 averaged over 10
participants. Here: 17 channels at 100 Hz from −200 to 790 ms, the official
whitening, single trials, two participants.

## Results

Validation: 200-way among held-out training concepts, 4 repetitions averaged.
Test: 200-way among the test images, 80 repetitions averaged, scored once,
with 95% Wilson intervals.

| Encoder | Participant | Best epoch | Validation top-1 | Validation top-5 | Validation top-1 at epoch 50 | Test top-1 | Test top-5 |
|---|---|---:|---:|---:|---:|---|---|
| MLP | sub-01 | 13 | 11.6% | 32.3% | 7.8% | 13.0% (9.0–18.4) | 45.0% (38.3–51.9) |
| MLP | sub-08 | 18 | 16.8% | 43.2% | 14.1% | 19.5% (14.6–25.5) | 56.0% (49.1–62.7) |
| TSConv | sub-01 | 12 | 10.8% | 31.3% | 8.0% | 14.5% (10.3–20.0) | 41.0% (34.4–47.9) |
| TSConv | sub-08 | 19 | 16.2% | 42.0% | 13.4% | 26.0% (20.4–32.5) | 55.5% (48.6–62.2) |

## Paired comparison on the test images

Both encoders ranked the same 200 test images, so each image is a pair.
McNemar's exact test counts the images that only one encoder gets right; with
no difference, each such image is equally likely to favor either encoder.

| Participant | Measure | Right only with TSConv | Right only with the MLP | p |
|---|---|---:|---:|---:|
| sub-01 | top-1 | 13 | 10 | 0.68 |
| sub-01 | top-5 | 18 | 26 | 0.29 |
| sub-08 | top-1 | 24 | 11 | 0.04 |
| sub-08 | top-5 | 20 | 21 | 1.00 |

## TSConv's accuracy against repetitions averaged

| Repetitions | sub-01 top-1 | sub-01 top-5 | sub-08 top-1 | sub-08 top-5 |
|---:|---:|---:|---:|---:|
| 1 | 4.1% | 14.7% | 6.1% | 20.3% |
| 2 | 6.0% | 19.8% | 9.2% | 28.2% |
| 5 | 9.3% | 27.6% | 15.3% | 41.2% |
| 10 | 11.7% | 31.8% | 18.3% | 46.7% |
| 20 | 11.9% | 35.1% | 21.1% | 52.0% |
| 40 | 14.2% | 39.2% | 24.8% | 54.0% |
| 80 | 14.5% | 41.0% | 26.0% | 55.5% |

## Expected and observed

| Expectation, written before the runs | Observed |
|---|---|
| TSConv's test top-1 within 5 points of the MLP's, for both participants | Wrong |
| No difference detectable on 200 images: McNemar's p on top-1 at least 0.05, for both participants | Wrong |
| TSConv overfits less: its validation top-1 falls less from the best epoch to epoch 50, for both participants | Wrong |
| sub-08 decodes better than sub-01 with TSConv as well | Right |

## Reading

The convolution decodes better than the MLP for both participants, and the
paired test confirms it for at least one, which suggests that structure
built in along time and across channels helps with this little data.

## Caveats

- Two participants, one seed, one setting per encoder; nothing was tuned.
- Each comparison runs four paired tests (two participants, top-1 and
  top-5). A single p just under 0.05 would not survive a Bonferroni
  correction (0.05 / 4 = 0.0125), so such a difference is suggestive, not
  established; a third participant or more seeds would settle it.
- Each test figure comes from 200 images; the paired test is the fair
  comparison, and it can only detect large differences.
- The convolution's kernels are rescaled from NICE's, not tuned for this data.

## Commands

```bash
modal run --detach -m eegdec.cloud --task train --subject 1 --config configs/contrastive/tsconv.yaml
modal run -m eegdec.cloud --task evaluate --subject 1 --config configs/contrastive/tsconv.yaml
modal run -m eegdec.cloud --task curve --subject 1 --config configs/contrastive/tsconv.yaml
```

## A Transformer over time patches

`eegdec.encoders.TransformerEncoder`, with
[`configs/contrastive/transformer.yaml`](../configs/contrastive/transformer.yaml):

1. Standardize every channel and time point, as for the other encoders.
2. Cut the trial into 10 patches of 10 time points (100 ms), each spanning all
   17 channels, and embed each patch linearly as a token of 128 values.
3. Add a learned position to each token, and relate the tokens with 4
   pre-norm Transformer layers of 4 attention heads (feed-forward width 512,
   GELU).
4. Average the 10 final tokens, project the average to 768 and scale it to
   unit length.

About 0.9 million weights. It trains like the MLP except for dropout, 0.1,
the usual Transformer setting, instead of 0.5.

| Encoder | Participant | Best epoch | Validation top-1 | Validation top-5 | Validation top-1 at epoch 50 | Test top-1 | Test top-5 |
|---|---|---:|---:|---:|---:|---|---|
| Transformer | sub-01 | 18 | 11.1% | 30.5% | 6.4% | 11.5% (7.8–16.7) | 35.5% (29.2–42.3) |
| Transformer | sub-08 | 18 | 16.0% | 40.1% | 11.8% | 14.0% (9.9–19.5) | 35.5% (29.2–42.3) |

Paired against the other encoders on the same 200 test images (McNemar's
exact test):

| Participant | Against | Measure | Right only with the Transformer | Right only with the other | p |
|---|---|---|---:|---:|---:|
| sub-01 | MLP | top-1 | 15 | 18 | 0.73 |
| sub-01 | MLP | top-5 | 17 | 36 | 0.01 |
| sub-01 | TSConv | top-1 | 15 | 21 | 0.41 |
| sub-01 | TSConv | top-5 | 25 | 36 | 0.20 |
| sub-08 | MLP | top-1 | 11 | 22 | 0.08 |
| sub-08 | MLP | top-5 | 9 | 50 | 0.00 |
| sub-08 | TSConv | top-1 | 11 | 35 | 0.00 |
| sub-08 | TSConv | top-5 | 9 | 49 | 0.00 |

The Transformer's accuracy against repetitions averaged:

| Repetitions | sub-01 top-1 | sub-01 top-5 | sub-08 top-1 | sub-08 top-5 |
|---:|---:|---:|---:|---:|
| 1 | 4.4% | 15.3% | 7.3% | 23.4% |
| 2 | 6.2% | 20.7% | 10.2% | 29.8% |
| 5 | 8.3% | 26.2% | 12.4% | 35.2% |
| 10 | 9.8% | 30.4% | 12.6% | 36.3% |
| 20 | 10.5% | 32.1% | 13.4% | 35.1% |
| 40 | 10.7% | 37.7% | 14.5% | 34.5% |
| 80 | 11.5% | 35.5% | 14.0% | 35.5% |

| Expectation, written before the runs | Observed |
|---|---|
| No gain over the MLP: the Transformer's test top-1 at most 2 points above the MLP's, for both participants | Right |
| No difference from the MLP detectable on 200 images: McNemar's p on top-1 at least 0.05, for both participants | Right |
| The Transformer overfits more: its validation top-1 falls more from the best epoch to epoch 50 than the MLP's, for both participants | Right |
| sub-08 decodes better than sub-01 with the Transformer as well | Right |

With 200 test images the Transformer and the MLP cannot be told apart:
neither is better for both participants with a paired test below 0.05.

At top-5 the gap is clearer. The Transformer ranks the right image among its
top five less often than the MLP for both participants (sub-08: 9 images
against 50, p < 0.001; sub-01: 17 against 36, p = 0.013), and less often
than the convolution for sub-08 at both top-1 and top-5 (p < 0.001). With
four paired tests per comparison, sub-08's differences survive a Bonferroni
correction (0.0125); sub-01's top-5 difference against the MLP falls just
short of it. The Transformer overfits: its validation top-1 falls from
11.1% and 16.0% at epoch 18 to 6.4% and 11.8% at epoch 50.

## Self-supervised pretraining of the Transformer

`eegdec.pretrain`, with
[`configs/pretrain/masked.yaml`](../configs/pretrain/masked.yaml), then
[`configs/contrastive/transformer-pretrained.yaml`](../configs/contrastive/transformer-pretrained.yaml):

1. Pool the training EEG of both participants, each standardized with its
   own fitting trials: 108,320 single trials, about 30 hours of EEG,
   and no images. The 200 validation concepts never reach pretraining and the
   test partition is never read; 100 more concepts (8,000 trials) are
   left out to check reconstruction.
2. Hide 5 of each trial's 10 patches behind one learned mask
   token, chosen at random for every trial and epoch.
3. Train the Transformer of the previous section, with a linear decoder, to
   reconstruct the hidden patches' standardized EEG (mean squared error on
   the hidden patches only), for 50 epochs.
4. Keep the trunk, every weight but the standardization and the head, and
   train contrastively from it exactly like the Transformer from scratch:
   only the starting weights differ. A run refuses a trunk that saw any of
   its validation concepts.

Predicting zero, the mean of the standardized EEG, gives a loss of
1.008 on the check trials.

| Pretraining epoch | Training loss | Check loss |
|---:|---:|---:|
| 1 | 0.868 | 0.811 |
| 5 | 0.724 | 0.696 |
| 10 | 0.659 | 0.636 |
| 25 | 0.613 | 0.594 |
| 50 | 0.584 | 0.572 |

| Start | Participant | Best epoch | Validation top-1 | Validation top-5 | Validation top-1 at epoch 50 | Test top-1 | Test top-5 |
|---|---|---:|---:|---:|---:|---|---|
| From scratch | sub-01 | 18 | 11.1% | 30.5% | 6.4% | 11.5% (7.8–16.7) | 35.5% (29.2–42.3) |
| Pretrained | sub-01 | 15 | 11.2% | 31.5% | 8.7% | 13.5% (9.4–18.9) | 34.0% (27.8–40.8) |
| From scratch | sub-08 | 18 | 16.0% | 40.1% | 11.8% | 14.0% (9.9–19.5) | 35.5% (29.2–42.3) |
| Pretrained | sub-08 | 18 | 16.3% | 41.0% | 12.4% | 16.5% (12.0–22.3) | 43.5% (36.8–50.4) |

Paired on the same 200 test images (McNemar's exact test):

| Participant | Measure | Right only when pretrained | Right only from scratch | p |
|---|---|---:|---:|---:|
| sub-01 | top-1 | 18 | 14 | 0.597 |
| sub-01 | top-5 | 33 | 36 | 0.810 |
| sub-08 | top-1 | 19 | 14 | 0.487 |
| sub-08 | top-5 | 33 | 17 | 0.033 |

| Expectation, written before the runs | Observed |
|---|---|
| Pretraining learns structure: the check loss at the last epoch is at most 0.9 times that of predicting zero | Right |
| Pretraining does not overfit: the check loss at the last epoch is within 2% of its lowest | Right |
| No gain in retrieval: the pretrained Transformer's test top-1 at most 2 points above the one from scratch, for both participants | Wrong |
| No difference detectable on 200 images: McNemar's p on top-1 at least 0.05, for both participants | Right |
| Pretraining speeds up training: the pretrained run's best epoch comes no later than the one from scratch, for both participants | Right |

Pretraining learned real structure: on concepts it never saw, it
reconstructs hidden patches with 43% less error than predicting
zero.
At top-1 it made no detectable difference: with 200 test images, neither
start is better for both participants with a paired test below 0.05.
At top-5 the paired test separates the two starts (sub-08: 33 images right only when pretrained, 17 only from scratch, p 0.033).
A p between 0.0125 and 0.05 is one of four paired tests, so it is
suggestive only: it would not survive a Bonferroni correction.

Pretraining saw about 30 hours of EEG from two people, all of it from
the experiment the decoder is trained on; EEG foundation models such as
LaBraM pretrain on about 2,500 hours from many datasets (Jiang et al.,
2024).

## References

- Song, Y., Liu, B., Li, X., Shi, N., Wang, Y. and Gao, X. (2024). Decoding
  natural images from EEG for object recognition. *ICLR 2024*.
- McNemar, Q. (1947). Note on the sampling error of the difference between
  correlated proportions or percentages. *Psychometrika* 12, 153–157.
- Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019). BERT:
  pre-training of deep bidirectional transformers for language
  understanding. *NAACL-HLT 2019*, 4171–4186.
- Jiang, W.-B., Zhao, L.-M. and Lu, B.-L. (2024). Large brain model for
  learning generic representations with tremendous EEG data in BCI.
  *ICLR 2024*.
