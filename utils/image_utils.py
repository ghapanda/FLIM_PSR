import numpy as np
import torch
import matplotlib.pyplot as plt

def clip_img(arr, perc=99.5):
    arr = np.copy(arr)
    
    # (H, W) or (C, H, W) or (B, C, H, W)
    if arr.ndim == 2:
        upper = np.percentile(arr, perc)
        arr = np.clip(arr, 0, upper)
        
    elif arr.ndim == 3:
        for c in range(arr.shape[0]):
            upper = np.percentile(arr[c], perc)
            arr[c] = np.clip(arr[c], 0, upper)
            
    elif arr.ndim == 4:
        B, C, H, W = arr.shape
        for b in range(B):
            for c in range(C):
                upper = np.percentile(arr[b, c], perc)
                arr[b, c] = np.clip(arr[b, c], 0, upper)
    else:
        raise ValueError(f"Unsupported input shape {arr.shape}")
    
    return arr

def normalize_np(arr, eps=1e-8):
    """
    Normalize a NumPy array using per-channel z-score normalization.

    Supports input shapes:
        - (C, H, W): Single image
        - (B, C, H, W): Batch of images

    Args:
        arr (np.ndarray): Input array to normalize.
        eps (float): Small constant to avoid division by zero.

    Returns:
        np.ndarray: Normalized array, same shape as input.
    """
    arr = np.asarray(arr)

    if arr.ndim == 3:
        # CHW
        mean = arr.mean(axis=(1, 2), keepdims=True)
        std = arr.std(axis=(1, 2), keepdims=True) + eps
        return (arr - mean) / std

    elif arr.ndim == 4:
        # BCHW
        mean = arr.mean(axis=(2, 3), keepdims=True)
        std = arr.std(axis=(2, 3), keepdims=True) + eps
        return (arr - mean) / std

    else:
        raise ValueError(f"Unsupported shape {arr.shape}, expected (C,H,W) or (B,C,H,W)")

def visualize_batch(input_batch, target_batch, max_display=8, input_channel=0):
    """
    Visualize a batch of input-target image pairs.

    Args:
        input_batch (torch.Tensor): Shape (B, C_in, H, W), normalized input tensor.
        target_batch (torch.Tensor): Shape (B, C_out, H, W), typically in range [-1, 1].
        max_display (int): Maximum number of images to display from the batch.
        input_channel (int): Which input channel to visualize (default=0).
    """
    input_batch = input_batch.cpu()
    target_batch = target_batch.cpu()

    batch_size = min(input_batch.shape[0], max_display)
    _, axes = plt.subplots(batch_size, 2, figsize=(8, 4 * batch_size))

    if batch_size == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(batch_size):
        # --- Input: show selected channel ---
        img_in = input_batch[i, input_channel].numpy()
        axes[i, 0].imshow(img_in, cmap='gray')
        axes[i, 0].set_title(f'Input[{i}] - Ch {input_channel}')
        axes[i, 0].axis('off')

        # --- Target: convert back from [-1, 1] to uint8 ---
        img_tar = target_batch[i].numpy()
        img_tar = ((img_tar + 1) / 2) * 255
        img_tar = img_tar.clip(0, 255).astype(np.uint8)

        if img_tar.shape[0] == 1:
            # grayscale target
            img_tar = img_tar[0]
            axes[i, 1].imshow(img_tar, cmap='gray')
        else:
            # color target (e.g. 3-channel H&E)
            img_tar = np.transpose(img_tar, (1, 2, 0))
            axes[i, 1].imshow(img_tar)

        axes[i, 1].set_title(f'Target[{i}]')
        axes[i, 1].axis('off')

    plt.tight_layout()
    plt.show()

def rescale_minus1_1_to_255(batch):
    # Tensor to numpy
    batch = ((batch + 1) * 127.5).clamp(0, 255).to(torch.uint8)
    batch = batch.permute(0, 2, 3, 1).squeeze(-1)
    batch = batch.contiguous().cpu().numpy()
    return batch

def convert_normalized_gray_to_uint8_np(img):
    """
    Convert a normalized single-channel image (mean=0, std=1)
    to a uint8 grayscale image in [0, 255].
    """
    # Map to [0, 1] first — optional clip to prevent outliers
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    # Scale to [0, 255] and convert to uint8
    img = (img * 255).astype(np.uint8)
    return img

def convert_normalized_rgb_to_uint8_np(img):
    """
    Convert a 3-channel RGB image with pixel values in [-1, 1]
    to a uint8 image with values in [0, 255].

    Args:
        img (np.ndarray): Input image of shape (H, W, 3) with values in [-1, 1]

    Returns:
        np.ndarray: Output image of shape (H, W, 3) with uint8 values in [0, 255]
    """
    img = (img + 1) * 127.5  # Map [-1, 1] → [0, 255]
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)

def normalize_per_channel(img):
    """
    Normalize each channel of a (H, W, C) image independently and return the normalized image.

    Args:
        img (np.ndarray): Input image of shape (H, W, C), dtype float or uint8

    Returns:
        norm_img (np.ndarray): Normalized image of shape (H, W, C), dtype float32
    """
    img = img.astype(np.float32)  # convert to float for safe math
    norm_img = np.zeros_like(img, dtype=np.float32)

    for c in range(img.shape[2]):
        channel = img[:, :, c]
        mean = channel.mean()
        std = channel.std() + 1e-8  # avoid divide-by-zero
        norm_img[:, :, c] = (channel - mean) / std

    return norm_img