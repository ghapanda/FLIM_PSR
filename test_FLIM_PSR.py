"""
FLImSR ROI Inference Script

Runs the trained GAN super-resolution model on paired ROI datasets and writes
output .mat files and normalized PNG images to results/testrun_<seed>/.

Expected data layout (relative to this script):
    Data/5x/   — low-resolution input  (.mat files)
    Data/1x/   — high-resolution target (.mat files)

Model checkpoint:
    model_checkpoints/K=5_GAN/<checkpoint>.pth

Edit init_parameters() to change data paths, model, or inference settings.
"""

import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import savemat

import cGAN
from utils.FLImSR_dataloader import load_roi_data


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class Config:
    def __init__(self, **entries):
        self.__dict__.update(entries)

    def save(self, filepath):
        with open(filepath, "w") as f:
            json.dump(self.__dict__, f, indent=4)

    @classmethod
    def load(cls, filepath):
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls(**data)


def init_parameters():
    base_dir = Path(__file__).parent
    return Config(**{
        # --- data ---
        "lr_data_dir":          str(base_dir / "Data" / "5x"),
        "hr_data_dir":          str(base_dir / "Data" / "1x"),
        "scale":                5,
        "use_intensity":        True,
        "use_lifetime":         True,
        "channels":             [1, 2, 4],
        "normalize":            True,
        "clip":                 True,
        "image_size":           256,
        "num_samples":          32,
        "save_normalized_images": True,
        "batch_size":           32,
        # --- model architecture ---
        "n_levels":             4,
        "input_channels":       6,
        "out_channels":         6,
        "n_channels":           64,
        "n_blocks":             5,
        # --- paths ---
        "model_path":  str(base_dir / "model_checkpoints" / "K=5_GAN"
                                    / "epoch_5060_2025-08-27_09-57-22.pth"),
        "save_dir":    str(base_dir / "results"),
        "fp16_scale_growth": 1e-3,
    })


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_to_hr_range(img: np.ndarray, hr_img: np.ndarray) -> np.ndarray:
    """Linearly scale img into [0, 1] using hr_img's value range."""
    lo, hi = np.min(hr_img), np.max(hr_img)
    if hi > lo:
        return (img - lo) / (hi - lo)
    return np.zeros_like(img)


def load_pair_superres_data(hr_data_dir, lr_data_dir, batch_size, image_size,
                            use_lifetime=True, use_intensity=False,
                            channels=None):
    if channels is None:
        channels = [1, 2, 4]
    yield from load_roi_data(
        lr_data_dir=lr_data_dir,
        hr_data_dir=hr_data_dir,
        batch_size=batch_size,
        image_size=image_size,
        use_intensity=use_intensity,
        use_lifetime=use_lifetime,
        channels=channels,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    config = init_parameters()

    # --- build model ---
    netG = cGAN.Generator(
        config,
        in_channels=config.input_channels,
        out_channels=config.out_channels,
        padding=1,
        batch_norm=False,
        pooling_mode="avgpool",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(config.model_path):
        raise FileNotFoundError(f"Checkpoint not found: {config.model_path}")
    checkpoint = torch.load(config.model_path, map_location=device)
    netG.load_state_dict(checkpoint['generator_state_dict'])
    netG.to(device)
    netG.eval()
    print(f"Loaded model:  {config.model_path}")
    print(f"Running on:    {device}")

    # --- load data ---
    print("Loading data...")
    data = load_pair_superres_data(
        config.hr_data_dir,
        config.lr_data_dir,
        config.batch_size,
        config.image_size,
        use_lifetime=config.use_lifetime,
        use_intensity=config.use_intensity,
        channels=config.channels,
    )
    print("Data loaded.\n")

    # --- inference loop ---
    for seed in range(1):
        random.seed(seed)
        np.random.seed(0)
        torch.manual_seed(seed)

        save_dir = os.path.join(config.save_dir, f"testrun_{seed}")
        os.makedirs(save_dir, exist_ok=True)
        print(f"Seed {seed}: writing outputs to {save_dir}")

        infer_times = []
        num_batches = config.num_samples // config.batch_size

        for batch_idx in range(num_batches):
            lr_batch, hr_batch = next(data)

            lr_upsampled = F.interpolate(
                lr_batch,
                size=(config.image_size, config.image_size),
                mode='bilinear',
                align_corners=False,
            ).to(device)

            t0 = time.time()
            with torch.no_grad():
                sr_batch = netG(lr_upsampled)
            infer_times.append(time.time() - t0)
            print(f"  Batch {batch_idx + 1}/{num_batches} — inference: {infer_times[-1]:.3f}s")

            sr_batch = sr_batch.contiguous()
            lr_upsampled = lr_upsampled.contiguous()

            for sample_idx in range(config.batch_size):
                for ch_idx in range(config.out_channels):
                    sr_img    = sr_batch[sample_idx, ch_idx].cpu().numpy()
                    hr_img    = hr_batch[sample_idx, ch_idx].cpu().numpy()
                    lr_img    = lr_upsampled[sample_idx, ch_idx].cpu().numpy()
                    lr_raw    = lr_batch[sample_idx, ch_idx].cpu().numpy()

                    tag = f"seed_{seed}_{batch_idx}_{sample_idx}_Ch{ch_idx + 1}"

                    savemat(
                        os.path.join(save_dir, f"{tag}.mat"),
                        {"out_img": sr_img, "hr_img": hr_img,
                         "lr_img": lr_img, "lr_img_raw": lr_raw},
                    )

                    if config.save_normalized_images:
                        sr_img = _normalize_to_hr_range(sr_img, hr_img)
                        lr_img = _normalize_to_hr_range(lr_img, hr_img)
                        lr_raw = _normalize_to_hr_range(lr_raw, hr_img)
                        hr_img = _normalize_to_hr_range(hr_img, hr_img)

                    plt.imsave(os.path.join(save_dir, f"{tag}_SR.png"),     sr_img)
                    plt.imsave(os.path.join(save_dir, f"{tag}_LR.png"),     lr_img)
                    plt.imsave(os.path.join(save_dir, f"{tag}_LR_raw.png"), lr_raw)
                    plt.imsave(os.path.join(save_dir, f"{tag}_SR_GT.png"),  hr_img)

            print(f"  Saved batch {batch_idx + 1} → {save_dir}")

        print("\nSampling complete.")
        if infer_times:
            print(f"Avg inference time: {sum(infer_times) / len(infer_times):.3f}s")


if __name__ == "__main__":
    main()
