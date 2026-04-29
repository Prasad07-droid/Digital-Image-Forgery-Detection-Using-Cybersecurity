"""
scoring.py
Combines outputs from all forensic modules to compute the final risk score and verdict.

SCORING MATRIX:
  EfficientNet ultra fake (≥90%)  → +5.5  (AI-generated: single signal enough)
  EfficientNet very strong (≥80%) → +4.5
  EfficientNet strong fake  (≥65%)→ +3.5
  EfficientNet weak fake    (<65%) → partial
  TruFor strong heatmap     → +3.2
  ELA anomaly               → +2.0
  Metadata anomaly          → +1.5
  Steganography anomaly     → +2.2

VERDICT RANGES:
  0–2.9  → AUTHENTIC
  3.0–3.9 → SUSPICIOUS
  4.0+    → TAMPERED
"""

from dataclasses import dataclass, field
from typing import List


# Score weights — calibrated for both AI-generated and traditional tampered images.
SCORE_EFFICIENTNET_ULTRA  = 5.5   # confidence ≥ 90% → single signal enough for TAMPERED
SCORE_EFFICIENTNET_VHIGH  = 4.5   # confidence ≥ 80% → very strong fake
SCORE_EFFICIENTNET_STRONG = 3.5   # confidence ≥ 65% → strong fake
SCORE_TRUFOR_STRONG       = 3.2
SCORE_ELA_ANOMALY         = 2.0
SCORE_METADATA_ANOMALY    = 1.5
SCORE_STEGANO_ANOMALY     = 2.2

# Thresholds for each module
EFFICIENTNET_ULTRA_THRESH = 0.90   # confidence ≥ 90% → ultra tier (AI-generated catch)
EFFICIENTNET_VHIGH_THRESH = 0.80   # confidence ≥ 80% → very high tier
EFFICIENTNET_FAKE_THRESH  = 0.65   # confidence ≥ 65% → strong fake
TRUFOR_HEATMAP_THRESH     = 0.40   # mean heatmap > 0.40 → strong tampering
ELA_ANOMALY_THRESH        = 15.0   # anomaly_score > 15 → ela anomaly


@dataclass
class ScoringResult:
    efficientnet_label:      str   = "REAL"
    efficientnet_confidence: float = 0.0
    trufor_global_score:     float = 0.0
    ela_anomaly_score:       float = 0.0
    metadata_anomaly_score:  float = 0.0
    stegano_suspicious:      bool  = False
    stegano_confidence:      float = 0.0

    # Computed
    score_breakdown: dict  = field(default_factory=dict)
    total_score:     float = 0.0
    verdict:         str   = "AUTHENTIC"
    verdict_emoji:   str   = "✅"
    reasoning:       List[str] = field(default_factory=list)


def compute_risk_score(
    efficientnet_label:      str,
    efficientnet_confidence: float,
    trufor_score:            float,
    ela_score:               float,
    metadata_score:          float,
    stegano_suspicious:      bool,
    stegano_confidence:      float = 0.0
) -> ScoringResult:
    """
    Aggregates all module outputs and computes the final forensic risk score.

    Args:
        efficientnet_label:      "REAL" or "FAKE"
        efficientnet_confidence: float 0–1
        trufor_score:            TruFor global tampering score 0–1
        ela_score:               ELA anomaly score (raw)
        metadata_score:          Metadata anomaly score
        stegano_suspicious:      bool
        stegano_confidence:      float 0–1

    Returns:
        ScoringResult dataclass with all scoring details
    """
    breakdown  = {}
    reasoning  = []
    total      = 0.0

    # ── EfficientNet contribution ──────────────────────────────────────────────
    # Graduated tiers: AI-generated images need high single-signal weight since
    # they won't trigger ELA / TruFor localization artifacts.
    if efficientnet_label == "FAKE" and efficientnet_confidence >= EFFICIENTNET_ULTRA_THRESH:
        pts = SCORE_EFFICIENTNET_ULTRA
        breakdown["EfficientNet (AI-generated / ultra)"] = pts
        reasoning.append(
            f"EfficientNet-B4 detected AI-generated / synthetic image with very high confidence "
            f"({efficientnet_confidence*100:.1f}%) — fully synthetic content identified"
        )
        total += pts
    elif efficientnet_label == "FAKE" and efficientnet_confidence >= EFFICIENTNET_VHIGH_THRESH:
        pts = SCORE_EFFICIENTNET_VHIGH
        breakdown["EfficientNet (very strong fake)"] = pts
        reasoning.append(
            f"EfficientNet-B4 predicted 'FAKE' with very high confidence ({efficientnet_confidence*100:.1f}%)"
        )
        total += pts
    elif efficientnet_label == "FAKE" and efficientnet_confidence >= EFFICIENTNET_FAKE_THRESH:
        pts = SCORE_EFFICIENTNET_STRONG
        breakdown["EfficientNet (strong fake)"] = pts
        reasoning.append(
            f"EfficientNet-B4 model predicted 'FAKE' with high confidence ({efficientnet_confidence*100:.1f}%)"
        )
        total += pts
    elif efficientnet_label == "FAKE":
        # Weak fake signal — partial score
        pts = SCORE_EFFICIENTNET_STRONG * efficientnet_confidence
        breakdown["EfficientNet (weak fake)"] = round(pts, 2)
        reasoning.append(
            f"EfficientNet-B4 model predicted 'FAKE' with low confidence ({efficientnet_confidence*100:.1f}%)"
        )
        total += pts
    else:
        breakdown["EfficientNet"] = 0.0

    # ── TruFor contribution ────────────────────────────────────────────────────
    if trufor_score >= TRUFOR_HEATMAP_THRESH:
        pts = SCORE_TRUFOR_STRONG
        breakdown["TruFor (strong heatmap)"] = pts
        reasoning.append(
            f"TruFor model detected localized tampering regions (global score: {trufor_score:.3f})"
        )
        total += pts
    elif trufor_score > 0.15:
        pts = SCORE_TRUFOR_STRONG * trufor_score
        breakdown["TruFor (partial)"] = round(pts, 2)
        reasoning.append(
            f"TruFor model detected secondary localized tampering signals (global score: {trufor_score:.3f})"
        )
        total += pts
    else:
        breakdown["TruFor"] = 0.0

    # ── ELA contribution ───────────────────────────────────────────────────────
    if ela_score >= ELA_ANOMALY_THRESH:
        pts = SCORE_ELA_ANOMALY
        breakdown["ELA anomaly"] = pts
        reasoning.append(
            f"Error Level Analysis (ELA) indicated significant compression inconsistency (score: {ela_score:.2f})"
        )
        total += pts
    elif ela_score > 5:
        pts = SCORE_ELA_ANOMALY * (ela_score / ELA_ANOMALY_THRESH)
        breakdown["ELA (mild)"] = round(pts, 2)
        total += pts
    else:
        breakdown["ELA"] = 0.0

    # ── Metadata contribution ──────────────────────────────────────────────────
    if metadata_score >= 1.5:
        pts = SCORE_METADATA_ANOMALY
        breakdown["Metadata anomaly"] = pts
        reasoning.append(
            "Metadata analysis revealed signs of post-capture processing or timestamp inconsistency"
        )
        total += pts
    elif metadata_score > 0:
        pts = min(metadata_score, SCORE_METADATA_ANOMALY)
        breakdown["Metadata (partial)"] = round(pts, 2)
        total += pts
    else:
        breakdown["Metadata"] = 0.0

    # ── Steganography contribution ─────────────────────────────────────────────
    if stegano_suspicious:
        pts = SCORE_STEGANO_ANOMALY
        breakdown["Steganography anomaly"] = pts
        reasoning.append(
            f"LSB analysis suggested potential hidden data (steganography confidence: {stegano_confidence:.2f})"
        )
        total += pts
    else:
        breakdown["Steganography"] = 0.0

    # ── Final verdict ──────────────────────────────────────────────────────────
    total = round(total, 2)

    if total < 3.0:
        verdict       = "AUTHENTIC"
        verdict_emoji = "✅"
    elif total < 4.0:
        verdict       = "SUSPICIOUS"
        verdict_emoji = "⚠️"
    else:
        verdict       = "TAMPERED"
        verdict_emoji = "🚨"

    if not reasoning:
        reasoning = ["No significant forensic anomalies were identified across multiple methods."]

    return ScoringResult(
        efficientnet_label      = efficientnet_label,
        efficientnet_confidence = efficientnet_confidence,
        trufor_global_score     = trufor_score,
        ela_anomaly_score       = ela_score,
        metadata_anomaly_score  = metadata_score,
        stegano_suspicious      = stegano_suspicious,
        stegano_confidence      = stegano_confidence,
        score_breakdown         = breakdown,
        total_score             = total,
        verdict                 = verdict,
        verdict_emoji           = verdict_emoji,
        reasoning               = reasoning
    )