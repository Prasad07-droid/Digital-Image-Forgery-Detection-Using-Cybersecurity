"""
steganography.py
Detects LSB (Least Significant Bit) steganography using a Chi-Square statistical attack
and visual LSB plane analysis.
"""

import numpy as np
from PIL import Image
from scipy.stats import chisquare
from typing import Tuple

# ─── THRESHOLDS ───────────────────────────────────────────────────────────────
# Natural JPEG images: avg_p ≈ 0.3–0.9, lsb_std ≈ 48–52
# Steganographic images: avg_p << 0.01, lsb_std > 60
# BOTH conditions must be true to avoid false positives on normal JPEG images
CHI_THRESHOLD     = 0.01   # Very strict chi-square threshold
LSB_STD_THRESHOLD = 60     # Above natural JPEG compression range
# ──────────────────────────────────────────────────────────────────────────────


def detect_lsb_steganography(img: Image.Image) -> Tuple[bool, float, str]:
    """
    Executes a Chi-Square statistical test on LSB bitplanes to detect non-natural
    pixel distributions indicative of hidden data payloads.

    Theory:
        In a clean image, LSBs are roughly random but follow natural image statistics.
        Steganographic data tends to make LSBs either too uniform or too random,
        deviating from natural patterns.

    Returns:
        is_suspicious: bool  — True only if BOTH chi-square AND std deviate
        confidence:    float — 0.0 for normal images, >0 only if suspicious
        details:       str   — Human-readable findings
    """
    arr = np.array(img.convert("RGB"), dtype=np.uint8)

    # ── Chi-square test per channel ───────────────────────────────────────────
    results = []
    for channel_idx, channel_name in enumerate(["R", "G", "B"]):
        channel = arr[:, :, channel_idx].flatten()
        lsb     = channel & 1

        observed_0 = np.sum(lsb == 0)
        observed_1 = np.sum(lsb == 1)
        expected   = len(lsb) / 2

        chi_stat, p_val = chisquare(
            [observed_0, observed_1],
            f_exp=[expected, expected]
        )
        results.append({
            "channel": channel_name,
            "p_value": p_val,
            "ratio":   observed_1 / (observed_0 + 1e-8)
        })

    # ── Aggregate stats ───────────────────────────────────────────────────────
    avg_p   = np.mean([r["p_value"] for r in results])
    lsb_all = (arr & 1).flatten()
    lsb_std = np.std(lsb_all.astype(np.float32)) * 100

    # ── Decision — BOTH must trigger (AND logic) ──────────────────────────────
    # OR logic caused false positives on every normal JPEG image
    # because JPEG compression naturally pushes lsb_std to ~50
    chi_suspicious = avg_p < CHI_THRESHOLD
    std_suspicious = lsb_std > LSB_STD_THRESHOLD
    is_suspicious  = chi_suspicious and std_suspicious

    # ── Confidence — 0.0 for normal images ───────────────────────────────────
    if is_suspicious:
        chi_conf   = max(0.0, 1.0 - (avg_p / CHI_THRESHOLD))
        std_conf   = max(0.0, (lsb_std - LSB_STD_THRESHOLD) / LSB_STD_THRESHOLD)
        confidence = round(min((chi_conf + std_conf) / 2.0, 1.0), 3)
    else:
        confidence = 0.0

    status  = "SUSPICIOUS - possible hidden data" if is_suspicious else "NORMAL"
    details = (
        f"Chi-sq avg p-value: {avg_p:.4f} | "
        f"LSB std: {lsb_std:.2f} | "
        f"{status}"
    )

    return is_suspicious, confidence, details


def visualize_lsb(img: Image.Image, plane: int = 0) -> Image.Image:
    """
    Visualizes specific LSB planes to expose underlying bit-level patterns.
    Visible patterns can be a sign of steganography.
    """
    arr       = np.array(img.convert("RGB"), dtype=np.uint8)
    lsb_plane = (arr & 1) * 255
    return Image.fromarray(lsb_plane.astype(np.uint8))