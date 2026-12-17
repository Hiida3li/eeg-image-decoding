# Across participants

Every result in [`contrastive.md`](contrastive.md) and
[`encoders.md`](encoders.md) trains and tests an encoder on one participant.
`eegdec.transfer` asks two questions across the two participants this project
holds, sub-01 and sub-08, with the same configs and no new setting.

## Method

- **Transfer.** The finished encoder of one participant decodes the other
  participant's test EEG, averaged over its 80 repetitions as always. It is
  scored as it was trained, and again after its input standardization is
  replaced by the other participant's own: the mean and spread of their
  training EEG at every channel and time point. That uses unlabeled EEG of
  the new participant and no image.
- **Pooling.** One encoder is trained on both participants' trials. Both saw
  the same 16,540 training images, so a participant's 4 trials of an image
  join the other's as further repetitions, 8 in all, after each participant's
  EEG is standardized by its own statistics. An image still never appears
  twice in a batch, the validation concepts are the same 200, and the best
  epoch is chosen on them. At the test, a participant's EEG goes through
  their own standardization.

All statistics come from the images a run fits on, never from its validation
concepts or from the test partition.

## Results

Intervals are 95%: Wilson for top-1 and top-5, a bootstrap over test images
for two-way identification (the share of comparisons with one other test
image that the image seen wins; chance 50%).

| Encoder | Trained on | Tested on | Top-1 | Top-5 | Two-way identification | Two-way, own input statistics |
|---|---|---|---|---|---|---|
| MLP | sub-01 | sub-01 | 13.0% (9.0–18.4) | 45.0% (38.3–51.9) | 92.6% (91.1–94.1) | |
| MLP | sub-01 | sub-08 | 1.5% (0.5–4.3) | 7.0% (4.2–11.4) | 66.8% (63.1–70.5) | 75.8% (72.5–79.1) |
| MLP | sub-08 | sub-08 | 19.5% (14.6–25.5) | 56.0% (49.1–62.7) | 95.2% (94.2–96.2) | |
| MLP | sub-08 | sub-01 | 2.5% (1.1–5.7) | 8.0% (5.0–12.6) | 64.2% (60.4–67.9) | 73.8% (70.6–77.0) |
| TSConv | sub-01 | sub-01 | 14.5% (10.3–20.0) | 41.0% (34.4–47.9) | 91.4% (89.4–93.1) | |
| TSConv | sub-01 | sub-08 | 5.0% (2.7–9.0) | 15.5% (11.1–21.2) | 75.2% (71.8–78.5) | 74.9% (71.5–78.1) |
| TSConv | sub-08 | sub-08 | 26.0% (20.4–32.5) | 55.5% (48.6–62.2) | 94.0% (92.4–95.5) | |
| TSConv | sub-08 | sub-01 | 2.5% (1.1–5.7) | 11.0% (7.4–16.1) | 73.4% (70.0–76.8) | 74.5% (71.1–77.7) |

Pooled against separate training, on the same 200 test images. "Lost vs won"
counts the images only the separate encoder gets right against those only
the pooled encoder gets right, with the exact McNemar test.

| Encoder | Tested on | Top-1, separate | Top-1, pooled | Lost vs won | Top-5, separate | Top-5, pooled | Lost vs won | Top-1 of the other participant's encoder |
|---|---|---:|---:|---|---:|---:|---|---:|
| MLP | sub-01 | 13.0% | 12.0% | 15 vs 13, p = 0.85 | 45.0% | 38.5% | 31 vs 18, p = 0.085 | 2.5% |
| MLP | sub-08 | 19.5% | 16.5% | 16 vs 10, p = 0.33 | 56.0% | 45.5% | 30 vs 9, p = 0.001 | 1.5% |
| TSConv | sub-01 | 14.5% | 14.0% | 11 vs 10, p = 1.00 | 41.0% | 37.5% | 28 vs 21, p = 0.39 | 2.5% |
| TSConv | sub-08 | 26.0% | 13.5% | 29 vs 4, p < 0.001 | 55.5% | 41.0% | 40 vs 11, p < 0.001 | 5.0% |

| Expectation, written before the runs | Observed |
|---|---|
| Transfer loses most of the decoding: an encoder's top-1 on the other participant is at most a third of its top-1 on its own, in every case | Wrong |
| Transfer stays above chance: two-way identification above 55%, in every case | Right |
| The other participant's input statistics change little: two-way identification within 3 points of the encoder as trained, in every case | Wrong |
| Pooling costs accuracy: the pooled encoder's top-1 is below the separate encoder's, in every case | Right |
| Pooling is far better than transfer: the pooled encoder's top-1 is at least twice the other participant's encoder's, in every case | Right |

On the other participant an encoder is the best match among all 200 for
1.5% to 5.0% of the test images, against 13.0% to 26.0% on its own,
and wins 64.2% to 75.2% of two-way comparisons. In 4 of 4 cases the 95%
interval of the two-way score lies above the 50% of chance.

Giving the encoder the other participant's own input statistics changes
two-way identification by -0.3 to +9.7 points.

One encoder trained on both participants reaches a top-1 of
12.0% to 16.5%, against 13.0% to 26.0% for encoders trained on one. Of the 8 paired tests,
3 fall below the Bonferroni threshold of 0.0125: MLP sub-08 top-5, TSConv sub-08 top-1, TSConv sub-08 top-5.

Against the expectations: on the other participant, more than a third of the top-1 was kept by the encoders TSConv sub-01 (5.0% of 14.5%); the other participant's input statistics moved two-way identification by more than 3 points for the encoders MLP sub-01 (+9.0), MLP sub-08 (+9.7).

Read with the tables, three things stand out.

Transfer is weak but not empty. Top-1 falls from 13.0% to 26.0% on an
encoder's own participant to 1.5% to 5.0% on the other, yet every two-way
score is well above 50%: an encoder trained on one participant still carries
something of what the other saw. The first expectation failed by one image.
TSConv trained on sub-01 gets 10 of sub-08's 200 test images right, and a
third of the 29 it gets right on sub-01 is fewer than 10.

The input statistics matter for the MLP and not for TSConv. With the other
participant's own statistics the MLP's two-way identification rises by 9.0
and 9.7 points, to 75.8% and 73.8%, and the intervals before and after do not
overlap. TSConv stays at about 75% either way, which is where the MLP
arrives. The third expectation assumed that the two participants' statistics
were alike; for the MLP they are not. A possible reason, not tested here: the
MLP reads every channel and time point as an input of its own, so a
participant's offset and scale at each point reach it directly, while TSConv
filters over time and channels first.

Pooling costs the participant who is decoded better. For sub-01 no test
separates the pooled encoder from the separate one. For sub-08 the pooled
encoder is worse in three of four tests, and TSConv's top-1 halves, from
26.0% to 13.5%. The pooled encoders end at 12.0% to 16.5% for both
participants, about the level of sub-01's own encoders. One encoder with no
part that knows the participant does not keep what sub-08's own encoder uses
beyond that level. The pooled runs also choose their epoch on validation
trials averaged over both participants, which matches neither test.

## Limits

- Two participants give two directions of transfer, not a population. The
  usual protocol, leaving one participant out and training on all others,
  needs more participants than this project holds.
- Each encoder was trained once, with one seed.
- The pooled encoder has no part that knows which participant a trial is
  from; a participant-specific input layer was not tried.

## Running it

```bash
modal run -m eegdec.cloud --task transfer --subject 1 --other 8 --config configs/contrastive/mlp.yaml
modal run -m eegdec.cloud --task pooled --subject 1 --other 8 --config configs/contrastive/mlp.yaml
modal run -m eegdec.cloud --task transfer --subject 1 --other 8 --config configs/contrastive/tsconv.yaml
modal run -m eegdec.cloud --task pooled --subject 1 --other 8 --config configs/contrastive/tsconv.yaml
```
