# Leakage-Aware and Explainable Brain Tumor MRI Classification

Major Project II, B.Tech Computer Engineering.
 - Team memebers
 - K Praveen Kumar
 - Ishika kaur 
 - shreesha  

=======
4-class classification of brain MRI slices (**glioma, meningioma, notumor, pituitary**)
with a duplicate/leakage audit, a leakage-free split, calibration, Grad-CAM
explainability and a Streamlit demo.

Public brain tumor MRI datasets often contain duplicate images across the
Training and Testing folders, which inflates reported accuracy. This project
checks the data first, removes shortcuts the model could exploit, and only then
trains and explains the models.

## Project status

| Week | Stage | Notebook | Status |
|------|-------|----------|--------|
| 1 | Data check (counts, integrity, formats, sizes) | `notebooks/00_data_check.ipynb` | Done |
| 2 | Preprocessing, cache, Dataset class, loader timing | `notebooks/01_preprocessing.ipynb` | Done |
| 3 | Duplicate audit (MD5 exact copies, pHash near-copies) inside and across Training/Testing | – | Next |
| – | Leakage-free split | – | Planned |
| – | Model training and evaluation | – | Planned |
| – | Calibration | – | Planned |
| – | Grad-CAM explainability ("inside-brain ratio" check) | – | Planned |
| – | Streamlit demo (`app/`) | – | Planned |

## Dataset

Two versions of the Kaggle Brain Tumor MRI dataset are used
(<!-- TODO: add the exact Kaggle link -->):

| | v1 (original release) | v2 (cleaned release) |
|---|---|---|
| Total images | 7,023 | 7,200 |
| Training / Testing | 5,712 / 1,311 | 5,600 / 1,600 |
| glioma | 1,621 | 1,800 |
| meningioma | 1,645 | 1,800 |
| notumor | 2,000 | 1,800 |
| pituitary | 1,757 | 1,800 |
| Class balance | unbalanced | balanced |

The data is **not** committed (`data/` is in `.gitignore`). Place it like this:

```
data/
├── v1/
│   ├── Training/{glioma,meningioma,notumor,pituitary}/
│   └── Testing/{glioma,meningioma,notumor,pituitary}/
└── v2/
    ├── Training/{glioma,meningioma,notumor,pituitary}/
    └── Testing/{glioma,meningioma,notumor,pituitary}/
```

Class folder names are matched case-insensitively (`Glioma`, `glioma`,
`glioma_tumor` all count as glioma). `data/` is treated as read-only; everything
generated goes to `outputs/`.

## Findings so far

### Week 1 – Data check

- **The data is usable.** All 14,223 files open and decode fully (0 corrupt).
- **Extension does not match content for 9 files.** They are named `.jpg` but
  stored as PNG (5 in v1, 4 in v2), and all 9 are `notumor`. Files are opened
  by content, not by extension.
- **Colour mode is linked to the class.** In v1, glioma is mostly greyscale
  (1,426 L vs 195 RGB) while notumor is almost all RGB (1,967 RGB vs 29 L).
  A model could learn "grey file = glioma" instead of tumour features.
- **Image size is linked to the class (source bias).** Only about 1% of notumor
  images are 512x512, against 84–100% for the three tumour classes, so the
  notumor images come from a different source.
- **Sizes vary a lot.** Widths range from 150 px to 1,920 px, with 387 (v1) and
  447 (v2) different sizes.
- **Duplicates are visible by eye** in the v1 sample grid; the audit will
  measure them.

### Week 2 – Preprocessing

Each step answers a Week 1 finding:

1. **Greyscale, copied to 3 identical channels** – removes the colour-mode
   shortcut while keeping the 3-channel input pretrained models expect.
2. **Crop the black border** – blur, Otsu threshold, remove specks, keep the
   largest blob, box + 2% margin. If no sensible blob is found (or it covers
   under 10% of the image), the full image is kept (fallback).
3. **Pad to square, then resize to 224x224** – keeps the brain's real shape.
4. **Cache** – the fixed steps run once and are saved as PNGs in
   `outputs/cache/`, so training does not repeat them every epoch.
5. **Augmentation (train only)** – flip, rotation ±10°, small
   brightness/contrast jitter, then ImageNet normalisation.

Results:

- **Crop fallback** was needed for only 10 of 7,023 v1 images (0.14%) and
  14 of 7,200 v2 images (0.19%), mostly notumor.
- **Cache size:** 181.1 MB (v1) + 185.7 MB (v2).
- **Dataset check:** one item is a `(3, 224, 224)` float32 tensor with three
  identical channels.
- **DataLoader speed** (500 training images, batch 32, train augmentations):

  | Source | num_workers | Pass 1 (s) | Pass 2 (s) | Pass 2 images/s |
  |---|---|---|---|---|
  | raw (crop every time) | 0 | 6.92 | 4.01 | 124.7 |
  | raw (crop every time) | 2 | 32.88 | 2.52 | 198.5 |
  | cached | 0 | 12.12 | 2.43 | 205.4 |
  | cached | 2 | 33.12 | 1.67 | 298.9 |

  Chosen setting: **cache + `num_workers=2`**. The cache is 1.7x faster than
  cropping on the fly. These are single measurements on one laptop, so read
  them as rough values.

## Repository structure

```
.
├── app/                  # Streamlit demo (planned)
├── docs/images/          # Figures for the report and README
├── notebooks/
│   ├── 00_data_check.ipynb      # Week 1: counts, integrity, formats, sizes
│   └── 01_preprocessing.ipynb   # Week 2: crop, cache, augmentation, Dataset
├── src/
│   └── data.py           # All helper code used by the notebooks
├── tests/                # Unit tests (planned)
├── requirements.txt
└── README.md
```

Generated at run time (not committed):

```
outputs/
├── plots/week1/          # class_counts, image_sizes, samples_v1, samples_v2
├── plots/week2/          # crop and augmentation examples, loader_timing.csv
├── splits/               # v1_original.csv, v2_original.csv, *_cache224.csv
└── cache/                # v1_224/, v2_224/ preprocessed PNGs
```

### `src/data.py`

All helper code lives in one module so that DataLoader worker processes can
import it on Windows. It provides:

- **Reproducibility:** `SEED` (42), `set_seed`
- **Indexing:** `find_versions`, `list_images`, `count_table`,
  `identify_versions`, `make_index_csv`
- **Integrity:** `inspect_images` (Pillow `verify()` + `load()`)
- **Preprocessing:** `build_cache`, `train_transforms`, `eval_transforms`
- **Dataset:** `MRIDataset(csv_path, split, transform, crop)` returning
  `(image tensor, label index)`; `CLASSES`, `IMAGENET_MEAN`, `IMAGENET_STD`
- **Timing and plots:** `time_loader`, `plot_class_counts`, `plot_sample_grid`,
  `plot_size_hist`, `plot_crop_examples`, `plot_augment_examples`,
  `plot_loader_timing`

## Setup

Developed with Python 3.12 on Windows with an NVIDIA GPU (PyTorch CUDA 12.6
builds).

```bash
git clone https://github.com/Praveen23-kk/brain-tumor-project-MP-2.git
cd brain-tumor-project-MP-2

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

`requirements.txt` pins every package and pulls the CUDA 12.6 wheels from the
PyTorch index. On a machine without that GPU setup, install the matching
`torch` and `torchvision` builds for your system first.

Main libraries: PyTorch, torchvision, timm, OpenCV, Pillow, scikit-learn,
pandas, matplotlib, ImageHash, grad-cam, Streamlit.

## How to run

1. Download both dataset versions into `data/v1/` and `data/v2/` as shown above.
2. Run the notebooks in order:
   - `notebooks/00_data_check.ipynb` – verifies the data and saves plots to
     `outputs/plots/week1/`.
   - `notebooks/01_preprocessing.ipynb` – writes the CSV index files to
     `outputs/splits/`, builds the 224x224 cache in `outputs/cache/`, and
     saves plots to `outputs/plots/week2/`. Re-running skips files that are
     already cached.

The notebooks switch to the project root automatically, so they can be started
from either the root or the `notebooks/` folder.

>>>>>>> 5b6299c3dc4b80a296aa27916cc3fcb75d96195b
## Team

- Praveen kumar
- Shireesha Bhavanam
- Ishika Kaur

4-class classification of brain MRI slices (**glioma, meningioma, notumor, pituitary**)
with a duplicate/leakage audit, a leakage-free split, calibration, Grad-CAM
explainability and a Streamlit demo.

Public brain tumor MRI datasets often contain duplicate images across the
Training and Testing folders, which inflates reported accuracy. This project
checks the data first, removes shortcuts the model could exploit, and only then
trains and explains the models.

## Project status

| Week | Stage | Notebook | Status |
|------|-------|----------|--------|
| 1 | Data check (counts, integrity, formats, sizes) | `notebooks/00_data_check.ipynb` | Done |
| 2 | Preprocessing, cache, Dataset class, loader timing | `notebooks/01_preprocessing.ipynb` | Done |
| 3 | Duplicate audit (MD5 exact copies, pHash near-copies) inside and across Training/Testing | – | Next |
| – | Leakage-free split | – | Planned |
| – | Model training and evaluation | – | Planned |
| – | Calibration | – | Planned |
| – | Grad-CAM explainability ("inside-brain ratio" check) | – | Planned |
| – | Streamlit demo (`app/`) | – | Planned |

## Dataset

Two versions of the Kaggle Brain Tumor MRI dataset are used
(<!-- TODO: add the exact Kaggle link -->):

| | v1 (original release) | v2 (cleaned release) |
|---|---|---|
| Total images | 7,023 | 7,200 |
| Training / Testing | 5,712 / 1,311 | 5,600 / 1,600 |
| glioma | 1,621 | 1,800 |
| meningioma | 1,645 | 1,800 |
| notumor | 2,000 | 1,800 |
| pituitary | 1,757 | 1,800 |
| Class balance | unbalanced | balanced |

The data is **not** committed (`data/` is in `.gitignore`). Place it like this:

```
data/
├── v1/
│   ├── Training/{glioma,meningioma,notumor,pituitary}/
│   └── Testing/{glioma,meningioma,notumor,pituitary}/
└── v2/
    ├── Training/{glioma,meningioma,notumor,pituitary}/
    └── Testing/{glioma,meningioma,notumor,pituitary}/
```

Class folder names are matched case-insensitively (`Glioma`, `glioma`,
`glioma_tumor` all count as glioma). `data/` is treated as read-only; everything
generated goes to `outputs/`.

## Findings so far

### Week 1 – Data check

- **The data is usable.** All 14,223 files open and decode fully (0 corrupt).
- **Extension does not match content for 9 files.** They are named `.jpg` but
  stored as PNG (5 in v1, 4 in v2), and all 9 are `notumor`. Files are opened
  by content, not by extension.
- **Colour mode is linked to the class.** In v1, glioma is mostly greyscale
  (1,426 L vs 195 RGB) while notumor is almost all RGB (1,967 RGB vs 29 L).
  A model could learn "grey file = glioma" instead of tumour features.
- **Image size is linked to the class (source bias).** Only about 1% of notumor
  images are 512x512, against 84–100% for the three tumour classes, so the
  notumor images come from a different source.
- **Sizes vary a lot.** Widths range from 150 px to 1,920 px, with 387 (v1) and
  447 (v2) different sizes.
- **Duplicates are visible by eye** in the v1 sample grid; the audit will
  measure them.

### Week 2 – Preprocessing

Each step answers a Week 1 finding:

1. **Greyscale, copied to 3 identical channels** – removes the colour-mode
   shortcut while keeping the 3-channel input pretrained models expect.
2. **Crop the black border** – blur, Otsu threshold, remove specks, keep the
   largest blob, box + 2% margin. If no sensible blob is found (or it covers
   under 10% of the image), the full image is kept (fallback).
3. **Pad to square, then resize to 224x224** – keeps the brain's real shape.
4. **Cache** – the fixed steps run once and are saved as PNGs in
   `outputs/cache/`, so training does not repeat them every epoch.
5. **Augmentation (train only)** – flip, rotation ±10°, small
   brightness/contrast jitter, then ImageNet normalisation.

Results:

- **Crop fallback** was needed for only 10 of 7,023 v1 images (0.14%) and
  14 of 7,200 v2 images (0.19%), mostly notumor.
- **Cache size:** 181.1 MB (v1) + 185.7 MB (v2).
- **Dataset check:** one item is a `(3, 224, 224)` float32 tensor with three
  identical channels.
- **DataLoader speed** (500 training images, batch 32, train augmentations):

  | Source | num_workers | Pass 1 (s) | Pass 2 (s) | Pass 2 images/s |
  |---|---|---|---|---|
  | raw (crop every time) | 0 | 6.92 | 4.01 | 124.7 |
  | raw (crop every time) | 2 | 32.88 | 2.52 | 198.5 |
  | cached | 0 | 12.12 | 2.43 | 205.4 |
  | cached | 2 | 33.12 | 1.67 | 298.9 |

  Chosen setting: **cache + `num_workers=2`**. The cache is 1.7x faster than
  cropping on the fly. These are single measurements on one laptop, so read
  them as rough values.

## Repository structure

```
.
├── app/                  # Streamlit demo (planned)
├── docs/images/          # Figures for the report and README
├── notebooks/
│   ├── 00_data_check.ipynb      # Week 1: counts, integrity, formats, sizes
│   └── 01_preprocessing.ipynb   # Week 2: crop, cache, augmentation, Dataset
├── src/
│   └── data.py           # All helper code used by the notebooks
├── tests/                # Unit tests (planned)
├── requirements.txt
└── README.md
```

Generated at run time (not committed):

```
outputs/
├── plots/week1/          # class_counts, image_sizes, samples_v1, samples_v2
├── plots/week2/          # crop and augmentation examples, loader_timing.csv
├── splits/               # v1_original.csv, v2_original.csv, *_cache224.csv
└── cache/                # v1_224/, v2_224/ preprocessed PNGs
```

### `src/data.py`

All helper code lives in one module so that DataLoader worker processes can
import it on Windows. It provides:

- **Reproducibility:** `SEED` (42), `set_seed`
- **Indexing:** `find_versions`, `list_images`, `count_table`,
  `identify_versions`, `make_index_csv`
- **Integrity:** `inspect_images` (Pillow `verify()` + `load()`)
- **Preprocessing:** `build_cache`, `train_transforms`, `eval_transforms`
- **Dataset:** `MRIDataset(csv_path, split, transform, crop)` returning
  `(image tensor, label index)`; `CLASSES`, `IMAGENET_MEAN`, `IMAGENET_STD`
- **Timing and plots:** `time_loader`, `plot_class_counts`, `plot_sample_grid`,
  `plot_size_hist`, `plot_crop_examples`, `plot_augment_examples`,
  `plot_loader_timing`

## Setup

Developed with Python 3.12 on Windows with an NVIDIA GPU (PyTorch CUDA 12.6
builds).

```bash
git clone https://github.com/Praveen23-kk/brain-tumor-project-MP-2.git
cd brain-tumor-project-MP-2

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

`requirements.txt` pins every package and pulls the CUDA 12.6 wheels from the
PyTorch index. On a machine without that GPU setup, install the matching
`torch` and `torchvision` builds for your system first.

Main libraries: PyTorch, torchvision, timm, OpenCV, Pillow, scikit-learn,
pandas, matplotlib, ImageHash, grad-cam, Streamlit.

## How to run

1. Download both dataset versions into `data/v1/` and `data/v2/` as shown above.
2. Run the notebooks in order:
   - `notebooks/00_data_check.ipynb` – verifies the data and saves plots to
     `outputs/plots/week1/`.
   - `notebooks/01_preprocessing.ipynb` – writes the CSV index files to
     `outputs/splits/`, builds the 224x224 cache in `outputs/cache/`, and
     saves plots to `outputs/plots/week2/`. Re-running skips files that are
     already cached.

The notebooks switch to the project root automatically, so they can be started
from either the root or the `notebooks/` folder.


