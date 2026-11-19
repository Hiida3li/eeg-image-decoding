# THINGS-EEG2 protocol card

How the THINGS-EEG2 data used here were recorded and preprocessed, what the
released files contain, and what exploring two participants showed. Sources:
the dataset paper (Gifford et al., 2022, *NeuroImage* 264, 119754,
<https://doi.org/10.1016/j.neuroimage.2022.119754>), the official preprocessing
code ([`gifale95/eeg_encoding`](https://github.com/gifale95/eeg_encoding),
`02_eeg_preprocessing`, commit `101997d`), and the released files as checked by
`eegdec.data.things_eeg2`.

## Experiment (dataset paper)

- 10 participants, each recorded in 4 sessions.
- The 1,854 THINGS concepts were split into 1,654 training and 200 test
  concepts that do not overlap: 10 images per training concept (16,540 images)
  and 1 image per test concept (200 images). The test images therefore show
  concepts that the training set never contains.
- Each training image was shown 4 times and each test image 80 times. Every
  session showed all test images and one half of the training images.
- Images came in rapid sequences of 20. Each sequence began and ended with
  750 ms of blank screen; each image was shown for 100 ms, and a new image
  began every 200 ms. After each sequence, participants reported with a key
  press whether a target image had appeared. Trials containing the target were
  excluded from analysis.
- EEG: 64-channel EASYCAP (10-10 system) with a Brainvision actiCHamp
  amplifier, recorded at 1000 Hz, filtered online between 0.1 and 100 Hz and
  referenced to Fz.

## Official preprocessing (code)

Applied to each session separately:

1. Channel selection: the 17 channels whose names begin with O or P
   (occipital and parietal), kept in recording order.
2. Target trials removed.
3. Epochs from −200 to 800 ms around image onset, baseline-corrected by the
   mean of −200 to 0 ms.
4. Resampled to 100 Hz.
5. Repetitions kept per session: 20 per test image and 2 per training image,
   drawn at random with a fixed seed.
6. Multivariate noise normalization: the noise covariance is estimated for each
   image at each time point (with shrinkage), averaged over time points and
   images, then averaged over the test and the training partition. The data are
   multiplied by the inverse square root of that average.

The sessions are then merged and the order of repetitions is shuffled with a
fixed seed, so a repetition's position does not reveal its session.

## Released files (checked by the loader)

| File | Shape | Content |
|---|---|---|
| `preprocessed_eeg_training.npy` | 16,540 × 4 × 17 × 100 | images × repetitions × channels × time points, float64 |
| `preprocessed_eeg_test.npy` | 200 × 80 × 17 × 100 | the same for the test images |

Channels in stored order: Pz, P3, P7, O1, Oz, O2, P4, P8, P1, P5, PO7, PO3, POz,
PO4, PO8, P6, P2. Time points: −200 to 790 ms, one every 10 ms.

## What the design implies

- **Neighboring images.** Every epoch also contains the responses to the image
  shown before it (onset at −200 ms) and to up to three images shown after it
  (200, 400 and 600 ms). Their order is random, so they carry no information
  about the trial's own image, but they make the mean response repeat every
  200 ms. The first image of a sequence has no predecessor, and the last ones
  lack some successors.
- **Baseline.** The baseline window, −200 to 0 ms, holds the response to the
  previous image, except for the first image of a sequence.
- **Whitening.** The whitening matrix averages test and training covariance, so
  the test EEG (not its labels) shaped how the training EEG was scaled.
- **Units and coverage.** Amplitudes are in whitened units, and whitening mixes
  neighboring channels, so scalp maps show where a response is rather than
  scalp potentials. The 17 channels cover only the back of the head.

## Observations on the test images of sub-01 and sub-08

Computed with `eegdec explore` (seed 0, 10 random splits). These are
observations, not choices: the test partition scores every model, so nothing
here sets a parameter (see [`decisions.md`](decisions.md)).

Split-half reliability: in each split, the 80 repetitions of every test image
are divided into two random halves, k repetitions of each half are averaged,
and the two averages are correlated across the 200 images, separately for every
channel and time point.

| | sub-01 | sub-08 |
|---|---|---|
| Peak of the evoked response at Oz (largest deflection, 50–250 ms) | 120 ms | 120 ms |
| Evoked response at Oz, correlated with itself 100 ms and 200 ms later | −0.738, 0.998 | −0.797, 0.998 |
| Reliability over all channels and time points, k = 1, 2, 5, 10, 20, 40 | 0.014, 0.024, 0.046, 0.079, 0.121, 0.176 | 0.025, 0.047, 0.088, 0.135, 0.193, 0.265 |
| Reliability per time point at k = 40: range before onset | −0.039 to 0.019 | −0.034 to 0.028 |
| Reliability per time point at k = 40: first above 0.1 | 70 ms | 60 ms |
| Reliability per time point at k = 40: peak | 0.61 at 110 ms | 0.80 at 110 ms |
| Reliability per time point at k = 40: last above 0.2 | 420 ms | 490 ms |
| Reliability per time point at k = 40: mean from 500 ms | 0.039 | 0.077 |

In both participants, information about the image is in roughly 60–500 ms
after its onset: reliability rises above 0.1 at 60–70 ms, peaks at 110 ms and
falls below 0.2 by 420–490 ms. It neither jumps nor drops at the onsets of the
following images. The mean evoked response, in contrast, repeats every 200 ms,
before and after onset alike: it is dominated by the image stream, not by one
image.

## Open questions

- **Time window of the encoder.** Chosen from training data or published
  settings, never from the observations above
  ([`decisions.md`](decisions.md)).
- **Whitening.** Whether to recompute it from the training partition only, as
  ATM (`ncclab-sustech/EEG_Image_decode`,
  `EEG-preprocessing/preprocessing_utils.py`) and UBP
  (`HaitaoWuTJU/Uncertainty-aware-Blur-Prior`,
  `preprocess/process_eeg_whiten.py`) do.
- **Extreme values.** Inspecting the training files showed rare extreme values
  (minimum −328.8 and maximum 85.15 against a standard deviation of 0.84); how
  to treat them is undecided.
