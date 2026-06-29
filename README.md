# FLIM-PSR — Pixel Super-Resolved Fluorescence Lifetime Imaging Microscopy

Conditional-GAN super-resolution for **Fluorescence Lifetime Imaging Microscopy (FLIM)**.
The model takes low-resolution (5×) lifetime + intensity ROIs and reconstructs
high-resolution (1×) targets. Each ROI is a 6-channel stack (lifetime + intensity
across channels 1, 2, and 4).

## Setup

```bash
conda create -n FLIM_PSR python=3.10
conda activate FLIM_PSR
pip install -r requirements.txt
```

> **GPU:** Inference runs on CUDA automatically if a GPU is available, otherwise it
> falls back to CPU. For GPU support, make sure your installed `torch` build matches
> your CUDA version (see https://pytorch.org/get-started/locally/).

## Project layout

```
.
├── test_FLIM_PSR.py            # Inference / evaluation entry point
├── cGAN.py                     # Generator (conditional GAN) architecture
├── requirements.txt
├── Data/
│   ├── 5x/                     # Low-resolution (input) ROI .mat files
│   ├── 1x/                     # High-resolution (target) ROI .mat files
│   └── _excluded_archive/      # Files excluded from the current subset (reversible)
├── model_checkpoints/
│   └── K=5_GAN/                # Trained generator weights (.pth)
├── pytorch_ssim/               # SSIM metric
├── utils/                      # Dataloaders, losses, image + test helpers
└── results/                    # Inference outputs (created at run time)
```

## Data format

Each **data pair** is one ROI identified by `(roi_id, sample)`, stored as three
per-channel MATLAB files in **both** `Data/5x` (LR input) and `Data/1x` (HR target):

```
roi_<roi_id>_Image_<sample>_Ch<1|2|4>.mat
```

Every `.mat` provides `LT_crop` (lifetime) and `INT_crop` (intensity) arrays, which
are stacked into the 6-channel tensor the model expects (LR ROIs are 51×51, HR ROIs
are 256×256).

## Running inference

```bash
conda activate FLIM_PSR
python test_FLIM_PSR.py
```

Key settings live in `init_parameters()` inside `test_FLIM_PSR.py`:

| Setting          | Default                                          | Description                              |
| ---------------- | ------------------------------------------------ | ---------------------------------------- |
| `lr_data_dir`    | `Data/5x`                                         | Low-resolution input ROIs                |
| `hr_data_dir`    | `Data/1x`                                         | High-resolution target ROIs              |
| `channels`       | `[1, 2, 4]`                                        | FLIM channels used                       |
| `image_size`     | `256`                                             | Output resolution                        |
| `num_samples`    | `32`                                              | Number of ROIs to process                |
| `batch_size`     | `32`                                              | Inference batch size                     |
| `model_path`     | `model_checkpoints/K=5_GAN/epoch_5060_*.pth`      | Generator checkpoint                     |
| `save_dir`       | `results/`                                         | Output directory                         |

## Outputs

Results are written to `results/testrun_<seed>/`. For every sample and channel:

- **`*.mat`** — raw arrays: `out_img` (super-resolved), `hr_img` (ground truth),
  `lr_img` (upsampled input), `lr_img_raw` (original LR input).
- **PNG previews** — `*_SR.png` (model output), `*_SR_GT.png` (ground truth),
  `*_LR.png` (upsampled input), `*_LR_raw.png` (raw input), normalized to the HR
  value range for visual comparison.

The script also prints per-batch and average inference times.

## Notes

- The dataloader builds filenames from exact `(roi_id, sample, channel)` tuples and
  requires all three channels present in **both** `5x` and `1x` for a pair to load.
- Corrupt or truncated `.mat` files will raise `OSError: could not read bytes` during
  loading — re-copy the affected ROI from its source if this happens.
- `Data/_excluded_archive/` holds ROIs not part of the current working subset; move
  files back into `Data/5x` and `Data/1x` to re-include them.
