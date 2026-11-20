# Classic baselines: classifying THINGS concepts from EEG

Can one person's EEG tell 50 THINGS concepts apart, with models written by
hand in NumPy (`foundations/`) and no deep learning? This document records the
method, the results for sub-01 and sub-08, what was expected before the runs,
and what the numbers do and do not show.

## Data and split

- **Training partition only.** The test images are never read.
- **Concepts and images** are chosen by hash with seed 0
  (`eegdec.data.splits`): 50 of the 1,654 training concepts, and per concept
  8 images to fit the models and 2 to validate them. That makes 400 fitting
  and 100 validation images, each recorded 4 times. Both participants use the
  same concepts, starting with `00059_bamboo`, `00063_bandanna` and
  `00072_barrel`.
- **Chance** is 2% (1 in 50).

## Method

- **Examples.** The 4 repetitions of an image are averaged in groups of
  k = 1, 2 or 4 ("pseudo-trials"), giving 4, 2 or 1 examples per image.
- **Features.** The whole epoch, −200 to 790 ms, as one of:
  - raw: 17 channels × 100 time points = 1,700 values;
  - windows: means over 50 ms windows, 17 × 20 = 340 values;
  - pca: the standardized raw signal projected on its 16, 64 or 256 leading
    principal components.

  Standardization and PCA learn their statistics from the fitting examples
  only.
- **Classifiers.**
  - kNN with squared L2 or correlation distance, after removing the mean
    pattern of the fitting examples.
  - Linear softmax classifier with L2 penalty, trained by minibatch SGD with
    momentum (learning rate 0.01, momentum 0.9, batch 64, 30 epochs).
- **Settings** (kNN's k ∈ {1, 5, 15, 30}, L2 ∈ {0.001, 0.01, 0.1, 1}, PCA
  components ∈ {16, 64, 256}) are chosen by 4-fold cross-validation over the
  fitting images. Folds are assigned by hash, 2 images per concept each, and
  all examples of one image stay in one fold. The chosen setting is refitted
  on all 400 fitting images and scored once on the 100 validation images.
- **Command:** `python -m foundations.classify --subject N` with
  `configs/foundations/classify50.yaml`, about 23 s per participant on an
  Apple-silicon MacBook Pro.

## Results

Validation accuracy (%), 100 validation images per participant:

| Features | Classifier | sub-01 k=1 | k=2 | k=4 | sub-08 k=1 | k=2 | k=4 |
|---|---|---:|---:|---:|---:|---:|---:|
| raw | kNN, L2 | 2.5 | 2.5 | 5.0 | 1.8 | 3.0 | 5.0 |
| raw | kNN, correlation | 3.0 | 5.0 | 1.0 | 4.2 | 6.0 | 12.0 |
| raw | softmax | 8.5 | 10.5 | **14.0** | 10.0 | 10.0 | **14.0** |
| windows | kNN, L2 | 2.5 | 3.0 | 4.0 | 2.5 | 4.0 | 5.0 |
| windows | kNN, correlation | 3.2 | 5.5 | 3.0 | 4.0 | 4.0 | 10.0 |
| windows | softmax | 6.2 | 11.0 | 8.0 | 9.0 | 10.5 | 10.0 |
| pca | kNN, L2 | 1.2 | 3.0 | 4.0 | 2.0 | 3.5 | 3.0 |
| pca | kNN, correlation | 3.2 | 4.5 | 4.0 | 4.2 | 6.5 | 9.0 |
| pca | softmax | 7.0 | 10.0 | **14.0** | 8.2 | 10.5 | 12.0 |

Cross-validated accuracy (%) of the chosen setting, over the fitting images:

| Features | Classifier | sub-01 k=1 | k=2 | k=4 | sub-08 k=1 | k=2 | k=4 |
|---|---|---:|---:|---:|---:|---:|---:|
| raw | kNN, L2 | 2.9 | 3.8 | 4.2 | 2.7 | 6.4 | 5.0 |
| raw | kNN, correlation | 4.0 | 5.0 | 5.5 | 4.5 | 7.9 | 10.2 |
| raw | softmax | 5.6 | 7.1 | 7.3 | 7.8 | 9.3 | 11.2 |
| windows | kNN, L2 | 3.1 | 3.6 | 4.0 | 2.8 | 5.1 | 4.8 |
| windows | kNN, correlation | 3.4 | 4.9 | 5.5 | 3.8 | 6.8 | 8.2 |
| windows | softmax | 5.8 | 7.9 | 4.8 | 7.4 | 8.0 | 10.0 |
| pca | kNN, L2 | 3.1 | 3.5 | 4.0 | 3.1 | 5.2 | 5.5 |
| pca | kNN, correlation | 3.9 | 4.4 | 4.8 | 4.1 | 6.5 | 8.5 |
| pca | softmax | 5.4 | 6.9 | 7.0 | 7.2 | 8.9 | 11.0 |

Every cell, with its chosen setting, is in `results.json` under
`~/research_runs/eeg_image_decoding/classify50/sub-NN/`.

## How far above chance

With 100 validation images and a chance rate of 2%, guessing reaches 6 or more
correct with probability 0.015, and 14 or more with probability 1.4 × 10⁻⁸
(one-sided binomial). Results of 6% or more are therefore clearly above
chance. The 95% interval of 14 correct out of 100 is 8.5–22.1% (Wilson). For
k = 1 and 2, the 400 or 200 validation examples come from the same 100
images and are not independent, so the image count sets the threshold.

## Findings

1. **The softmax classifier is above chance in every cell**, for both
   participants: 6.2–14%. The best cells reach 14%, seven times chance, with
   4 repetitions averaged (raw for both participants, PCA for sub-01).
2. **Averaging repetitions helps.** k = 4 is at least as good as k = 1 in 16
   of 18 rows. Averaging shrinks the noise of each example while the concept
   signal stays.
3. **kNN stays close to chance**, except correlation kNN for sub-08 at k = 4
   (9–12%). L2 distance is the weakest. kNN weighs all 1,700 features equally,
   and most of them are noise; the softmax classifier learns which channels
   and time points carry the concept, and pools many weak features.
4. **Window means are about as good as the raw signal**, except for softmax
   at k = 4 (8–10% against 14%).
5. **Cross-validation chose** 15–30 neighbors for kNN in 27 of 36 cells, a
   small L2 penalty (0.001 or 0.01) in 11 of 18 softmax cells, and 256 PCA
   components, the largest on offer, in all 6 softmax cells.

## Expected and observed

These expectations were written before the runs.

| Expectation | Observed |
|---|---|
| All cells 1–8%; most k = 1 cells 2–4% | Right for kNN (1.2–4.2% at k = 1); wrong for softmax (6.2–14%) |
| k = 4 at least as good as k = 1 in most rows | Right: 16 of 18 rows |
| Best cell 5–7%, softmax or correlation kNN at k = 4; possibly nothing above 6% for sub-01 | Right classifier, wrong size: 14% for both participants |
| sub-08 better than sub-01 | Mostly: cross-validated accuracy is higher for sub-08 in 24 of 27 cells; the best validation cells tie |
| kNN with L2 weakest; correlation better | Right, except sub-01 at k = 4 |
| Window means about as good as raw | Mostly; lower for softmax at k = 4 |
| Large k, strong L2, few PCA components | Large k mostly right; L2 and PCA wrong (small penalties, 256 components) |

The expectations rested on split-half reliability averaged over every channel
and time point (0.014 and 0.025 for single repetitions). That average
understates what a linear classifier can do, because the classifier weighs
the informative features and pools them.

## Caveats

- **One split.** All cells are scored on the same 100 validation images, so
  they are not independent, and the best cell's 95% interval spans 8.5–22%.
- **Validation above cross-validation.** Validation accuracy is higher than
  cross-validated accuracy in 17 of 18 softmax cells (equal in one). Part of
  the gap is expected: the final model fits 8 images per concept, the
  cross-validation models only 6. Part may be this particular draw of images.
- **Grid edge.** Softmax always chose the largest PCA grid value (256), so a
  larger grid might do slightly better.
- **The whole epoch** is used, including the responses to neighboring images;
  the time window is not tuned here (see `decisions.md`).
- **Two participants** out of ten.

## Open checks

- Repeat the comparison over 5 seeds, each with its own concepts and images,
  and report the mean and spread.
- A permutation test: the same pipeline with shuffled concept labels.
- A wider PCA grid, and all ten participants.
