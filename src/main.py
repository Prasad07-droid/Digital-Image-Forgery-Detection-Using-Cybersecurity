"""
main.py
process_evidence() - Central orchestrator for the forensic pipeline.
Coordinates parallel and sequential execution of all analytical modules.
"""

import os
import time
import tempfile
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

# Import all modules
from metadata        import extract_metadata
from forensics       import compute_ela, ela_to_heatmap
from steganography   import detect_lsb_steganography, visualize_lsb
from model_inference import load_model, predict, GradCAM, overlay_gradcam
from trufor_inference import run_trufor, heatmap_to_image
from scoring         import compute_risk_score, ScoringResult


@dataclass
class EvidenceReport:
    """Complete analysis report for a single image asset."""
    image_path:       str
    original_image:   Image.Image = None

    # Per-module results
    metadata:         dict          = field(default_factory=dict)
    ela_image:        Image.Image   = None
    ela_score:        float         = 0.0
    gradcam_image:    Image.Image   = None
    lsb_image:        Image.Image   = None
    trufor_heatmap:   Image.Image   = None  # Localized tampering heatmap
    stegano_details:  str           = ""
    stegano_flag:     bool          = False
    stegano_conf:     float         = 0.0
    efficientnet_label: str         = "REAL"
    efficientnet_conf:  float       = 0.0
    trufor_score:     float         = 0.0

    # Final verdict
    scoring:          Optional[ScoringResult] = None
    processing_time:  float = 0.0
    error:            str = ""


# Global model cache — loaded once at startup and reused across requests
_MODEL_CACHE = {}

def _get_model():
    if "efficientnet" not in _MODEL_CACHE:
        _MODEL_CACHE["efficientnet"] = load_model()
        _MODEL_CACHE["gradcam"]      = GradCAM(_MODEL_CACHE["efficientnet"])
    return _MODEL_CACHE["efficientnet"], _MODEL_CACHE["gradcam"]


def process_evidence(image_path: str) -> EvidenceReport:
    """
    Primary orchestrator function performing comprehensive forensic analysis on the provided image path.

    Analytical Pipeline:
    1. Image Acquisition: Load and standardize image data.
    2. Parallel Analysis: Concurrent execution of metadata, ELA, and steganography modules.
    3. Deep Learning Inference: Execution of EfficientNet-B4 and TruFor categorization and localization.
    4. Evidence Fusion: Integration of multi-method results into a unified score.
    5. Reporting: Final report generation.

    Args:
        image_path: Path to uploaded image

    Returns:
        EvidenceReport with all analysis results
    """
    start_time = time.time()
    report     = EvidenceReport(image_path=image_path)

    try:
        # -- Stage 1: Image Acquisition -----------------------------------------
        report.original_image = Image.open(image_path).convert("RGB")
        img = report.original_image

        # -- Stage 2: Parallel Forensic Analysis ---------------------------------
        def run_metadata():
            return extract_metadata(image_path)

        def run_ela():
            ela_img, ela_score, _ = compute_ela(img)
            return ela_img, ela_score

        def run_stegano():
            suspicious, conf, details = detect_lsb_steganography(img)
            lsb_vis = visualize_lsb(img)
            return suspicious, conf, details, lsb_vis

        with ThreadPoolExecutor(max_workers=3) as executor:
            fut_meta   = executor.submit(run_metadata)
            fut_ela    = executor.submit(run_ela)
            fut_steg   = executor.submit(run_stegano)

            report.metadata                          = fut_meta.result()
            report.ela_image, report.ela_score        = fut_ela.result()
            (report.stegano_flag, report.stegano_conf,
             report.stegano_details, report.lsb_image) = fut_steg.result()

        # -- Stage 3: Deep Learning Inference ------------------------------------
        model, gradcam = _get_model()

        # EfficientNet prediction
        label, conf = predict(model, img)
        report.efficientnet_label = label
        report.efficientnet_conf  = conf

        # Grad-CAM: class_idx=0 for FAKE, class_idx=1 for REAL (alphabetical ImageFolder order)
        class_idx = 0 if label == "FAKE" else 1
        heatmap   = gradcam.generate(img, class_idx=class_idx)
        report.gradcam_image = overlay_gradcam(img, heatmap)

        # TruFor
        trufor_hmap, trufor_rmap, trufor_global = run_trufor(img)
        report.trufor_score   = trufor_global
        report.trufor_heatmap = heatmap_to_image(
            trufor_hmap,
            original_size=(img.width, img.height)
        )

        # -- Stage 4: Logical Evidence Fusion & Scoring -------------------------
        report.scoring = compute_risk_score(
            efficientnet_label      = report.efficientnet_label,
            efficientnet_confidence = report.efficientnet_conf,
            trufor_score            = report.trufor_score,
            ela_score               = report.ela_score,
            metadata_score          = report.metadata.get("anomaly_score", 0.0),
            stegano_suspicious      = report.stegano_flag,
            stegano_confidence      = report.stegano_conf
        )

    except Exception as e:
        report.error = str(e)
        import traceback
        traceback.print_exc()

    report.processing_time = round(time.time() - start_time, 2)
    return report