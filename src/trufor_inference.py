"""
trufor_inference.py
Generates tampered region heatmaps using the TruFor neural network model.
Uses pre-trained TruFor weights; no additional fine-tuning required.

Setup:
    git clone https://github.com/grip-unina/TruFor
    pip install -r TruFor/requirements.txt
    Download weights: trufor.pth.tar → models/trufor/
"""

import torch
import numpy as np
from PIL import Image
import cv2
from typing import Tuple

# Add TruFor repository to the system path (clone repo or add manually)
import sys
sys.path.insert(0, "TruFor")

TRUFOR_WEIGHTS = "models/trufor/trufor.pth.tar"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trufor_model():
    """Loads the TruFor model from pre-trained weights."""
    try:
        # TruFor model loading (repo-specific imports)
        from test_docker import trufor_test
        return "trufor_ready"
    except ImportError:
        return None


def run_trufor(img: Image.Image) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Executes TruFor forensic localization inference.

    Returns:
        heatmap: numpy array [H,W] — tampered region probability (0–1)
        reliability_map: numpy array [H,W] — confidence map
        global_score: float — overall tampering score (0–1)
    """
    try:
        # Invoke the actual TruFor inference routine
        # (depends on the structure of the cloned TruFor repository)
        from test_docker import run_inference_on_image

        print("[TruFor] Running actual TruFor model inference...")
        result = run_inference_on_image(
            img_path=None,
            pil_image=img,
            weights_path=TRUFOR_WEIGHTS,
            device=DEVICE
        )
        heatmap         = result["detection_map"]     # [H,W] float32
        reliability_map = result["reliability_map"]   # [H,W] float32
        global_score    = float(result["score"])

        print(f"[TruFor] Model score: {global_score:.4f}")
        return heatmap, reliability_map, global_score

    except Exception as e:
        print(f"[TruFor] Model unavailable ({type(e).__name__}: {e}). Using ELA-based fallback.")
        return _trufor_fallback(img)


def _trufor_fallback(img: Image.Image) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    ELA-based fallback used when TruFor model is unavailable.
    Generates an approximate heatmap using compression error analysis.
    Note: This is a fallback approximation — use TruFor in production.

    Score mapping:
        ELA anomaly_score 0  → TruFor fallback 0.00 (clean)
        ELA anomaly_score 15 → TruFor fallback 0.40 (threshold)
        ELA anomaly_score 30 → TruFor fallback 0.70 (strong)
        ELA anomaly_score 50+→ TruFor fallback 1.00 (capped)
    """
    from forensics import compute_ela

    ela_img, anomaly_score, _ = compute_ela(img)
    ela_arr  = np.array(ela_img.convert("L"), dtype=np.float32) / 255.0
    # Apply Gaussian blur to smooth the ELA output
    smooth   = cv2.GaussianBlur(ela_arr, (21, 21), 0)
    reliability = np.ones_like(smooth) * 0.5  # Low confidence (fallback)

    # ── FIX: Derive score from proper ELA anomaly_score instead of heatmap mean ──
    # anomaly_score is in range ~0–50+; normalize to 0–1 relative to threshold=15
    # At anomaly_score=15 (ELA threshold) → 0.40 (TruFor heatmap threshold)
    # This ensures tampered images produce a meaningful signal in scoring.py
    ELA_NORMALIZE_MAX = 37.5   # anomaly_score at which global_score hits 1.0
    global_score = min(float(anomaly_score) / ELA_NORMALIZE_MAX, 1.0)

    print(f"[TruFor Fallback] ELA anomaly_score={anomaly_score:.3f} → fallback global_score={global_score:.4f}")
    return smooth, reliability, global_score


def heatmap_to_image(heatmap: np.ndarray,
                     original_size: tuple,
                     colormap=cv2.COLORMAP_INFERNO) -> Image.Image:
    """
    Rescales and colorizes a probability heatmap into a PIL Image for visualization.
    Args:
        original_size: (width, height) tuple
    """
    # Scale 0–1 float range to 0–255 uint8
    h_norm  = np.clip(heatmap, 0, 1)
    h_uint8 = (h_norm * 255).astype(np.uint8)
    h_resized = cv2.resize(h_uint8, original_size)
    colored   = cv2.applyColorMap(h_resized, colormap)
    colored   = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return Image.fromarray(colored)