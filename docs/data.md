# Data

The repository contains no data. This page lists the files the code reads,
where they come from, their terms of use, and how they are checked.

## THINGS-EEG2

EEG from 10 participants who viewed images from the THINGS database in rapid
serial visual presentation (Gifford et al., 2022, *NeuroImage* 264, 119754,
<https://doi.org/10.1016/j.neuroimage.2022.119754>). The dataset is published on
OSF under CC BY 4.0: <https://osf.io/3jk45/>.

| Files | OSF component | Size |
|---|---|---|
| `sub-01.zip` … `sub-10.zip`: preprocessed EEG, one archive per participant | [anp5v](https://osf.io/anp5v/files/osfstorage) | 1.1 GB each |
| `test_images.zip`, `image_metadata.npy`, `LICENSE.txt` | [y63gw](https://osf.io/y63gw/files/osfstorage) | 8.1 MB, 657 kB, 3 kB |
| `training_images.zip` | [y63gw](https://osf.io/y63gw/files/osfstorage) | 655 MB |

Each participant archive holds two pickled Python dictionaries:

- `preprocessed_eeg_training.npy`: 16,540 images × 4 repetitions × 17 channels ×
  100 time points;
- `preprocessed_eeg_test.npy`: 200 images × 80 repetitions × 17 channels × 100
  time points.

They contain the 17 occipital and parietal channels from −200 to 800 ms around
image onset at 100 Hz, as described in
[`configs/data/things_eeg2.yaml`](../configs/data/things_eeg2.yaml). Row *i* of
each array belongs to the *i*-th image folder in sorted order; the image set
wiki on OSF describes the matching. Because the files are pickles, they are
opened only after their checksums have been verified.

The same OSF component also offers `sub-XX__63_channels.zip` (4.0 GB each) with
all 63 channels. The code here uses the 17-channel release.

## Terms of use of the images

The images come from the THINGS database (Hebart et al., 2019,
<https://doi.org/10.1371/journal.pone.0223792>). Its license, `LICENSE.txt` in
the image set, states that each image's copyright belongs to its owner, that
the images are available for research only under fair use, and that
reproducing or distributing them, or modified versions, requires the owners'
consent. The images are therefore never committed to this repository.

## Layout

`EEGDEC_DATA_ROOT` (default `~/research_data/eeg_image_decoding`) holds the
files under the folder names used by the dataset's own code:

```text
things_eeg2/
├── preprocessed_data/
│   ├── sub-01/
│   │   ├── preprocessed_eeg_test.npy
│   │   └── preprocessed_eeg_training.npy
│   └── sub-08/
│       ├── preprocessed_eeg_test.npy
│       └── preprocessed_eeg_training.npy
└── image_set/
    ├── LICENSE.txt
    ├── image_metadata.npy
    ├── test_images/
    │   ├── 00001_aircraft_carrier/aircraft_carrier_06s.jpg
    │   ├── …
    │   └── 00200_wok/wok_12s.jpg
    └── training_images/
        └── 1,654 concept folders of 10 images each
```

`datasets.lock.yaml` records exactly these files: the preprocessed EEG of
participants 1 and 8, the 200 test and 16,540 training images, the image
metadata and the license. With one record per image it is about 3 MB.

## Download and unpack

On OSF, download single files with the ⋮ menu of each row. The "Download As
Zip" button packs every file of the component (about 51 GB for the EEG).

```bash
DATA=~/research_data/eeg_image_decoding/things_eeg2
mkdir -p "$DATA/preprocessed_data" "$DATA/image_set"
for s in 01 08; do
  unzip -j ~/Downloads/sub-$s.zip -d "$DATA/preprocessed_data/sub-$s"
done
unzip ~/Downloads/test_images.zip -d "$DATA/image_set"
unzip ~/Downloads/training_images.zip -d "$DATA/image_set"
mv ~/Downloads/image_metadata.npy ~/Downloads/LICENSE.txt "$DATA/image_set/"
```

Safari unpacks archives after downloading unless "Open 'safe' files after
downloading" is turned off (Settings → General). If it has, move the unpacked
folders instead:

```bash
mv ~/Downloads/sub-01 ~/Downloads/sub-08 "$DATA/preprocessed_data/"
mv ~/Downloads/test_images ~/Downloads/training_images "$DATA/image_set/"
mv ~/Downloads/image_metadata.npy ~/Downloads/LICENSE.txt "$DATA/image_set/"
```

## Check

```bash
eegdec data verify
```

compares every file under the data root with `datasets.lock.yaml` and lists
each missing, changed or unexpected file. Hidden files and the `cache/` folder
are skipped. After adding data, `eegdec data manifest` records the files again,
and the updated `datasets.lock.yaml` is committed.
