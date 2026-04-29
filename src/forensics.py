"""
forensics.py
Implements Error Level Analysis (ELA) to detect JPEG re-compression artifacts.
Tampered regions exhibit distinct compression error levels compared to the original.
"""

import numpy as np
from PIL import Image
import io
import cv2
from typing import Tuple

ELA_QUALITY    = 95    # Re-compression quality
ELA_SCALE      = 20   # Brightness amplification factor
ELA_THRESHOLD  = 15   # Anomaly threshold (mean pixel difference)


def compute_ela(img: Image.Image, quality: int = ELA_QUALITY) -> Tuple[Image.Image, float, bool]:
    """
    Performs Error Level Analysis (ELA) to detect JPEG compression inconsistencies.

    Approach:
    1. Resave image at target quality.
    2. Calculate absolute difference between original and resaved versions.
    3. Amplify differences to highlight potential tampering regions.

    Args:
        img (Image.Image): The input PIL Image.
        quality (int): The JPEG quality level to use for re-compression (default: ELA_QUALITY).

    Returns:
        ela_image: PIL Image (amplified difference)
        anomaly_score: float (0 = normal, higher = more anomalous)
        is_anomalous: bool (True if anomaly_score exceeds ELA_THRESHOLD)
    """
    # Step 1: Re-compress the original image at the specified quality
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    compressed = Image.open(buf).convert("RGB")

    # Step 2: Convert images to NumPy arrays
    orig_arr = np.array(img.convert("RGB"), dtype=np.float32)
    comp_arr = np.array(compressed, dtype=np.float32)

    # Step 3: Compute the absolute difference
    diff = np.abs(orig_arr - comp_arr)

    # Step 4: Amplify the differences for ELA visualization
    ela_amplified = np.clip(diff * ELA_SCALE, 0, 255).astype(np.uint8)
    ela_image = Image.fromarray(ela_amplified)

    # Step 5: Calculate anomaly score based on high difference regions
    mean_diff     = diff.mean()
    max_diff      = diff.max()
    # High variance in a small region often indicates splicing
    region_var    = _compute_regional_variance(diff)
    anomaly_score = float(mean_diff + 0.1 * region_var)
    is_anomalous  = anomaly_score > ELA_THRESHOLD

    return ela_image, anomaly_score, is_anomalous


def _compute_regional_variance(diff_arr: np.ndarray) -> float:
    """
    Divides the image into blocks and computes the variance of mean differences.
    Spliced images often show some blocks with significantly higher differences.

    Args:
        diff_arr (np.ndarray): The absolute difference array (H, W, C).

    Returns:
        float: The variance of block means.
    """
    gray = diff_arr.mean(axis=2)  # Grayscale
    h, w = gray.shape
    block_size = 32
    block_means = []

    for y in range(0, h - block_size, block_size):
        for x in range(0, w - block_size, block_size):
            block = gray[y:y+block_size, x:x+block_size]
            block_means.append(block.mean())

    if not block_means:
        return 0.0
    return float(np.var(block_means))


def ela_to_heatmap(ela_image: Image.Image) -> Image.Image:
    """Converts raw ELA difference into a visual forensic heatmap."""
    ela_gray = np.array(ela_image.convert("L"))
    heatmap  = cv2.applyColorMap(ela_gray, cv2.COLORMAP_HOT)
    heatmap  = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return Image.fromarray(heatmap)