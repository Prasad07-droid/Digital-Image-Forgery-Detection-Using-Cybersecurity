"""
metadata.py
Analyzes image metadata and EXIF data for forensic anomalies.
Inconsistencies detected in metadata are strong indicators of potential tampering.
"""

import hashlib
import os
from PIL import Image
from PIL.ExifTags import TAGS
from datetime import datetime
from typing import Dict, Any


def extract_metadata(image_path: str) -> dict:
    """
    Extracts and evaluates EXIF metadata for forensic anomalies.
    Calculates an 'anomaly_score' based on missing common fields or presence of editing software.
    """
    result = {
        "file_name":     os.path.basename(image_path),
        "file_size_kb":  round(os.path.getsize(image_path) / 1024, 2),
        "md5":           "",
        "sha256":        "",
        "format":        "",
        "mode":          "",
        "dimensions":    "",
        "exif":          {},
        "anomalies":     [],
        "anomaly_score": 0.0
    }

    # ── File hashes ────────────────────────────────────────────────────────────
    with open(image_path, "rb") as f:
        data = f.read()
    result["md5"]    = hashlib.md5(data).hexdigest()
    result["sha256"] = hashlib.sha256(data).hexdigest()

    # ── PIL info ───────────────────────────────────────────────────────────────
    try:
        img = Image.open(image_path)
        result["format"]     = img.format or "UNKNOWN"
        result["mode"]       = img.mode
        result["dimensions"] = f"{img.width} × {img.height}"

        # Extract raw EXIF tags
        exif_raw = img._getexif()
        if exif_raw:
            for tag_id, value in exif_raw.items():
                tag = TAGS.get(tag_id, str(tag_id))
                # Convert complex EXIF value types to plain strings
                if isinstance(value, bytes):
                    value = value.hex()
                elif not isinstance(value, (str, int, float)):
                    value = str(value)
                result["exif"][tag] = value

        # ── Anomaly detection ──────────────────────────────────────────────────
        anomalies = []
        score = 0.0

        # 1. Software tag check — detect known image editing applications
        software = result["exif"].get("Software", "").lower()
        editing_tools = ["photoshop", "gimp", "lightroom", "capture one",
                         "affinity", "pixelmator", "paint.net"]
        for tool in editing_tools:
            if tool in software:
                anomalies.append(f"Editing software detected: {software}")
                score += 1.5
                break

        # 2. DateTime inconsistency check
        dt_orig = result["exif"].get("DateTimeOriginal", "")
        dt_mod  = result["exif"].get("DateTime", "")
        if dt_orig and dt_mod and dt_orig != dt_mod:
            anomalies.append(
                f"Timestamp mismatch detected: DateTimeOriginal={dt_orig}, DateTime={dt_mod}"
            )
            score += 1.0

        # 3. No EXIF at all — suspicious (cameras typically embed EXIF on capture)
        if not result["exif"]:
            anomalies.append("No EXIF data — metadata stripped (suspicious)")
            score += 0.8

        # 4. GPS block inconsistency check
        if "GPSInfo" in result["exif"]:
            gps = result["exif"]["GPSInfo"]
            if gps == "0" or gps == {}:
                anomalies.append("Empty GPS block present")
                score += 0.3

        # 5. Thumbnail vs main image size mismatch
        thumbnail = result["exif"].get("ThumbnailImage", None)
        if thumbnail and img.width > 0:
            pass  # Advanced check — thumbnail decode required

        result["anomalies"]     = anomalies
        result["anomaly_score"] = round(score, 2)

    except Exception as e:
        result["anomalies"].append(f"Metadata read error: {str(e)}")

    return result