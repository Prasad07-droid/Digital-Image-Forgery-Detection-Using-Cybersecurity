import os
import sys
import time
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image

# Local imports from your project
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import process_evidence
from report_gen import generate_pdf_report


# -------------------------------------------------------------
# PAGE SETUP
# -------------------------------------------------------------
st.set_page_config(
    page_title="ForensicAI | Enterprise Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -------------------------------------------------------------
# THEME / CSS
# -------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #0b1020;
        --panel: #11182d;
        --panel-2: #17213b;
        --panel-3: #1f2b4a;
        --text: #e8eefc;
        --muted: #9fb0d3;
        --line: rgba(255,255,255,0.08);
        --blue: #4f8cff;
        --cyan: #33d1ff;
        --green: #1fce7a;
        --amber: #f5b942;
        --red: #ff5d5d;
        --shadow: 0 10px 30px rgba(0,0,0,0.25);
        --radius: 18px;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at top right, rgba(79,140,255,0.14), transparent 22%),
            radial-gradient(circle at top left, rgba(51,209,255,0.08), transparent 18%),
            linear-gradient(180deg, #0a1020 0%, #0b1120 100%);
        color: var(--text);
    }

    #MainMenu, footer, header {visibility: hidden;}
    .block-container {
        max-width: 1480px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: rgba(11, 16, 32, 0.96);
        border-right: 1px solid var(--line);
    }

    [data-testid="stFileUploadDropzone"] {
        border: 1.6px dashed rgba(79,140,255,0.4) !important;
        background: rgba(255,255,255,0.02) !important;
        border-radius: 18px !important;
    }

    [data-testid="stFileUploadDropzone"] * {
        color: var(--muted) !important;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.015));
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: var(--shadow);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-size: 12px !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
    }

    [data-testid="stMetricValue"] {
        color: white !important;
        font-weight: 800 !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 14px !important;
        border: 1px solid rgba(79,140,255,0.35) !important;
        background: linear-gradient(135deg, #326ef1 0%, #4f8cff 50%, #33d1ff 100%) !important;
        color: white !important;
        font-weight: 700 !important;
        min-height: 48px !important;
        box-shadow: 0 10px 24px rgba(53,124,255,0.25) !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 14px 30px rgba(53,124,255,0.32) !important;
    }

    [data-baseweb="tab-list"] {
        gap: 10px;
        background: transparent !important;
    }

    [data-baseweb="tab"] {
        border-radius: 14px 14px 0 0 !important;
        background: rgba(255,255,255,0.03) !important;
        color: var(--muted) !important;
        border: 1px solid var(--line) !important;
        padding: 10px 16px !important;
    }

    [aria-selected="true"][data-baseweb="tab"] {
        color: white !important;
        background: rgba(79,140,255,0.12) !important;
        border-color: rgba(79,140,255,0.35) !important;
    }

    [data-baseweb="tab-panel"] {
        background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.018));
        border: 1px solid var(--line);
        border-radius: 0 18px 18px 18px;
        padding: 22px;
        box-shadow: var(--shadow);
    }

    .hero {
        padding: 24px 28px;
        border-radius: 22px;
        background:
            linear-gradient(135deg, rgba(79,140,255,0.16), rgba(51,209,255,0.08)),
            linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.02));
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: var(--shadow);
        margin-bottom: 18px;
    }

    .hero-title {
        font-size: 32px;
        font-weight: 800;
        color: white;
        margin: 0;
    }

    .hero-subtitle {
        color: var(--muted);
        font-size: 14px;
        margin-top: 6px;
    }

    .status-pill {
        display: inline-block;
        padding: 8px 14px;
        border-radius: 999px;
        background: rgba(31,206,122,0.14);
        color: #8ff0bf;
        border: 1px solid rgba(31,206,122,0.25);
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }

    .panel {
        background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.015));
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 20px;
        box-shadow: var(--shadow);
    }

    .panel-title {
        color: white;
        font-size: 18px;
        font-weight: 700;
        margin-bottom: 6px;
    }

    .panel-subtitle {
        color: var(--muted);
        font-size: 13px;
        margin-bottom: 16px;
    }

    .small-label {
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 1px;
        font-size: 11px;
        font-weight: 700;
        margin-bottom: 6px;
    }

    .meta-chip {
        display: inline-block;
        padding: 7px 10px;
        border-radius: 999px;
        margin: 0 8px 8px 0;
        background: rgba(255,255,255,0.04);
        border: 1px solid var(--line);
        color: #d7e3ff;
        font-size: 12px;
    }

    .verdict-card {
        border-radius: 22px;
        padding: 24px;
        border: 1px solid var(--line);
        box-shadow: var(--shadow);
        margin-top: 10px;
        margin-bottom: 14px;
    }

    .verdict-authentic {
        background: linear-gradient(135deg, rgba(31,206,122,0.18), rgba(31,206,122,0.05));
        border-color: rgba(31,206,122,0.25);
    }

    .verdict-suspicious {
        background: linear-gradient(135deg, rgba(245,185,66,0.18), rgba(245,185,66,0.05));
        border-color: rgba(245,185,66,0.25);
    }

    .verdict-tampered {
        background: linear-gradient(135deg, rgba(255,93,93,0.18), rgba(255,93,93,0.05));
        border-color: rgba(255,93,93,0.25);
    }

    .verdict-ai-generated {
        background: linear-gradient(135deg, rgba(167,100,255,0.20), rgba(110,60,210,0.06));
        border-color: rgba(167,100,255,0.30);
    }

    .verdict-label {
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 1.4px;
        font-size: 11px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .verdict-value {
        color: white;
        font-size: 34px;
        font-weight: 800;
        line-height: 1.1;
    }

    .risk-track {
        width: 100%;
        height: 10px;
        border-radius: 999px;
        background: rgba(255,255,255,0.08);
        overflow: hidden;
        margin-top: 12px;
    }

    .risk-fill {
        height: 100%;
        border-radius: 999px;
    }

    .signal-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 16px;
        min-height: 122px;
    }

    .signal-name {
        color: var(--muted);
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 10px;
    }

    .signal-score {
        color: white;
        font-size: 28px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .signal-note {
        color: var(--muted);
        font-size: 12px;
        line-height: 1.5;
    }

    .good { color: #8ff0bf; }
    .warn { color: #ffd37a; }
    .bad  { color: #ff9898; }

    .sidebar-title {
        color: white;
        font-size: 22px;
        font-weight: 800;
        margin-bottom: 3px;
    }

    .sidebar-sub {
        color: var(--muted);
        font-size: 12px;
        margin-bottom: 18px;
    }

    .side-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 14px;
        margin-bottom: 12px;
    }

    .mono {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        color: #cfe0ff;
        font-size: 12px;
        word-break: break-all;
    }

    .divider {
        height: 1px;
        background: var(--line);
        margin: 18px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------
def safe_value(v, default="N/A"):
    return default if v is None or v == "" else v


def verdict_to_class(verdict: str) -> str:
    mapping = {
        "AUTHENTIC":     "verdict-authentic",
        "SUSPICIOUS":    "verdict-suspicious",
        "TAMPERED":      "verdict-tampered",
    }
    return mapping.get(verdict, "verdict-suspicious")


def verdict_color(verdict: str) -> str:
    return {
        "AUTHENTIC":    "#1fce7a",
        "SUSPICIOUS":   "#f5b942",
        "TAMPERED":     "#ff5d5d",
    }.get(verdict, "#4f8cff")


def signal_note(score, low, high, ok_text, warn_text, bad_text):
    if score is None:
        return "warn", "Signal unavailable"
    if score < low:
        return "good", ok_text
    if score < high:
        return "warn", warn_text
    return "bad", bad_text


def render_image_or_placeholder(title: str, img_obj, caption: str = ""):
    st.markdown(f'<div class="panel-title">{title}</div>', unsafe_allow_html=True)
    if img_obj is not None:
        st.image(img_obj, use_container_width=True, caption=caption if caption else None)
    else:
        st.info(f"{title} not available for this run.")


def build_executive_summary(report):
    s = report.scoring
    lines = []

    if s.verdict == "TAMPERED":
        lines.append("Multiple forensic signals indicate a high probability of image manipulation.")
    elif s.verdict == "SUSPICIOUS":
        lines.append("The image contains mixed signals and should be reviewed manually before any final decision.")
    else:
        lines.append("No strong tampering indicators were detected across the active forensic modules.")

    if getattr(s, "efficientnet_label", None) == "FAKE":
        lines.append(f"The primary classifier flagged the sample as FAKE with {s.efficientnet_confidence * 100:.1f}% confidence.")
    else:
        lines.append(f"The primary classifier leaned REAL with {s.efficientnet_confidence * 100:.1f}% confidence.")

    if getattr(report, "ela_score", 0) > 15.0:
        lines.append("ELA indicates compression inconsistency beyond the configured alert threshold.")

    if getattr(report, "trufor_score", 0) > 0.40:
        lines.append("Localization analysis detected suspicious regions consistent with potential editing activity.")

    if getattr(report, "stegano_flag", False):
        lines.append("LSB analysis suggests the possible presence of hidden payload data.")

    anomalies = report.metadata.get("anomalies", []) if getattr(report, "metadata", None) else []
    if anomalies:
        lines.append(f"Metadata review found {len(anomalies)} anomaly signal(s) that may impact provenance confidence.")

    return " ".join(lines)


# -------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-title">ForensicAI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Enterprise Image Integrity Dashboard</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="side-card">
            <div class="small-label">Platform Status</div>
            <div class="status-pill">● System Ready</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="side-card">
            <div class="small-label">Active Modules</div>
            <div style="color:#dbe7ff;font-size:13px;line-height:1.9;">
                • EfficientNet-B4 Classifier<br>
                • Grad-CAM Explainability<br>
                • Error Level Analysis (ELA)<br>
                • TruFor Localization<br>
                • EXIF / Metadata Inspection<br>
                • LSB Steganography Scan
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="side-card">
            <div class="small-label">Decision Thresholds</div>
            <div style="color:#dbe7ff;font-size:13px;line-height:1.9;">
                <span class="good">AUTHENTIC</span> → 0.0 to 3.0<br>
                <span class="warn">SUSPICIOUS</span> → 3.0 to 4.0<br>
                <span class="bad">TAMPERED</span> → 4.0+
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="side-card">
            <div class="small-label">Model Snapshot</div>
            <div style="color:#dbe7ff;font-size:13px;line-height:1.9;">
                Backbone: EfficientNet-B4<br>
                Explainability: Grad-CAM<br>
                Focus: Integrity Screening
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -------------------------------------------------------------
# HERO
# -------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:20px;flex-wrap:wrap;">
            <div>
                <p class="hero-title">Image Integrity Analysis Dashboard</p>
                <div class="hero-subtitle">
                    Industry-style forensic workspace for evidence intake, explainable AI scoring, localization, metadata validation, and report export.
                </div>
            </div>
            <div class="status-pill">Case Workflow Active</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------
# INPUT AREA
# -------------------------------------------------------------
left, right = st.columns([1.2, 0.8], gap="large")

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Evidence Intake</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-subtitle">Upload a supported image to run the full forensic pipeline.</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload image evidence",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        label_visibility="collapsed",
    )
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown(
        f"""
        <div class="panel">
            <div class="panel-title">Operational Notes</div>
            <div class="panel-subtitle">Recommended for project demos, panel presentations, and report generation.</div>
            <div class="small-label">Supported Formats</div>
            <div>
                <span class="meta-chip">JPG</span>
                <span class="meta-chip">JPEG</span>
                <span class="meta-chip">PNG</span>
                <span class="meta-chip">WEBP</span>
                <span class="meta-chip">BMP</span>
            </div>
            <div class="divider"></div>
            <div class="small-label">Analysis Pipeline</div>
            <div style="color:#dbe7ff;font-size:13px;line-height:1.9;">
                1. Preview & metadata capture<br>
                2. CNN classification<br>
                3. Explainability visualization<br>
                4. Compression anomaly analysis<br>
                5. Tamper localization<br>
                6. Metadata & hidden data review
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -------------------------------------------------------------
# PROCESS FILE
# -------------------------------------------------------------
if uploaded:
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    try:
        img = Image.open(tmp_path)
        file_size_kb = round(os.path.getsize(tmp_path) / 1024, 2)

        st.markdown("<br>", unsafe_allow_html=True)

        p1, p2 = st.columns([0.85, 1.15], gap="large")
        with p1:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="panel-title">Evidence Preview</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-subtitle">Uploaded sample and basic intake metadata.</div>', unsafe_allow_html=True)
            st.image(tmp_path, use_container_width=True)
            st.markdown('<div class="small-label" style="margin-top:14px;">File Attributes</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <span class="meta-chip">Name: {uploaded.name}</span>
                <span class="meta-chip">Resolution: {img.size[0]} × {img.size[1]}</span>
                <span class="meta-chip">Size: {file_size_kb} KB</span>
                <span class="meta-chip">Type: {suffix.replace('.', '').upper()}</span>
                <span class="meta-chip">Captured: {datetime.now().strftime('%d %b %Y, %I:%M %p')}</span>
                """,
                unsafe_allow_html=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with p2:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="panel-title">Run Analysis</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-subtitle">Launch the end-to-end pipeline and generate an explainable forensic verdict.</div>', unsafe_allow_html=True)

            run_analysis = st.button("Run Forensic Analysis", use_container_width=True, type="primary")

            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown('<div class="small-label">Expected Outputs</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <div style="color:#dbe7ff;font-size:13px;line-height:1.9;">
                    • Final verdict with risk score<br>
                    • CNN prediction + confidence<br>
                    • Grad-CAM explainability view<br>
                    • ELA anomaly scoring<br>
                    • TruFor heatmap localization<br>
                    • Metadata anomalies and hash values<br>
                    • PDF export for submission
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

        if run_analysis:
            start = time.time()
            with st.spinner("Analyzing evidence across all forensic modules..."):
                report = process_evidence(tmp_path)
            runtime = round(time.time() - start, 2)

            if getattr(report, "error", None):
                st.error(f"Analysis failed: {report.error}")
            else:
                s = report.scoring
                # Max possible score with new graduated EfficientNet (ultra=5.5) + TruFor + ELA + Meta + Steg
                max_score = 5.5 + 3.2 + 2.0 + 1.5 + 2.2
                risk_pct = min((s.total_score / max_score) * 100, 100)
                vcolor = verdict_color(s.verdict)
                vclass = verdict_to_class(s.verdict)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class="verdict-card {vclass}">
                        <div style="display:flex;justify-content:space-between;gap:18px;align-items:flex-start;flex-wrap:wrap;">
                            <div>
                                <div class="verdict-label">Final Verdict</div>
                                <div class="verdict-value">{safe_value(s.verdict_emoji, '🧪')} {safe_value(s.verdict, 'UNKNOWN')}</div>
                                <div style="color:#cddafe;margin-top:10px;font-size:14px;max-width:820px;line-height:1.65;">
                                    {build_executive_summary(report)}
                                </div>
                            </div>
                            <div style="min-width:260px;">
                                <div class="small-label">Composite Risk Score</div>
                                <div style="font-size:34px;font-weight:800;color:white;">{s.total_score:.1f} / {max_score:.1f}</div>
                                <div style="color:#cddafe;font-size:13px;margin-top:6px;">Processing time: {runtime}s</div>
                                <div class="risk-track">
                                    <div class="risk-fill" style="width:{risk_pct:.1f}%; background: linear-gradient(90deg, #4f8cff, {vcolor});"></div>
                                </div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Classifier Label", safe_value(s.efficientnet_label))
                m2.metric("Model Confidence", f"{safe_value(round(s.efficientnet_confidence * 100, 1), 0)}%")
                m3.metric("ELA Score", f"{safe_value(round(report.ela_score, 2), 0)}")
                m4.metric("TruFor Score", f"{safe_value(round(report.trufor_score, 3), 0)}")

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown('<div class="panel-title">Signal Contribution</div>', unsafe_allow_html=True)
                st.markdown('<div class="panel-subtitle">Weighted module contributions used in the final risk score.</div>', unsafe_allow_html=True)

                breakdown = getattr(s, "score_breakdown", {}) or {}
                if breakdown:
                    cols = st.columns(len(breakdown))
                    for col, (name, score) in zip(cols, breakdown.items()):
                        with col:
                            if score < 1.0:
                                signal_cls = "good"
                            elif score < 2.0:
                                signal_cls = "warn"
                            else:
                                signal_cls = "bad"
                            st.markdown(
                                f"""
                                <div class="signal-card">
                                    <div class="signal-name">{name}</div>
                                    <div class="signal-score {signal_cls}">+{score:.1f}</div>
                                    <div class="signal-note">Contribution toward final verdict.</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                else:
                    st.info("Score breakdown not available.")
                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                tabs = st.tabs([
                    "Executive Review",
                    "Explainability",
                    "ELA & Localization",
                    "Metadata & Integrity",
                    "Export",
                ])

                with tabs[0]:
                    a, b, c = st.columns(3, gap="large")

                    with a:
                        level, note = signal_note(
                            s.efficientnet_confidence * 100,
                            55,
                            80,
                            "Classifier confidence is mild and may need corroboration.",
                            "Classifier confidence is moderate.",
                            "Classifier confidence is strong for this decision.",
                        )
                        st.markdown(
                            f"""
                            <div class="signal-card">
                                <div class="signal-name">Primary CNN Result</div>
                                <div class="signal-score {level}">{safe_value(s.efficientnet_label)}</div>
                                <div class="signal-note">{note}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with b:
                        level, note = signal_note(
                            report.ela_score,
                            8,
                            15,
                            "Compression profile looks consistent.",
                            "Some irregularities exist but remain borderline.",
                            "Compression inconsistency strongly suggests edited regions.",
                        )
                        st.markdown(
                            f"""
                            <div class="signal-card">
                                <div class="signal-name">ELA Compression Signal</div>
                                <div class="signal-score {level}">{report.ela_score:.2f}</div>
                                <div class="signal-note">{note}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with c:
                        level, note = signal_note(
                            report.trufor_score,
                            0.20,
                            0.40,
                            "No strong localization evidence was found.",
                            "Localized signal is present but not conclusive.",
                            "Localized tamper signal exceeds review threshold.",
                        )
                        st.markdown(
                            f"""
                            <div class="signal-card">
                                <div class="signal-name">Localization Signal</div>
                                <div class="signal-score {level}">{report.trufor_score:.3f}</div>
                                <div class="signal-note">{note}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown('<div class="panel-title">Case Notes</div>', unsafe_allow_html=True)
                    st.write(build_executive_summary(report))

                with tabs[1]:
                    x1, x2 = st.columns(2, gap="large")
                    with x1:
                        render_image_or_placeholder(
                            "Submitted Evidence",
                            tmp_path,
                            "Original uploaded file",
                        )
                    with x2:
                        render_image_or_placeholder(
                            "Grad-CAM Explainability",
                            getattr(report, "gradcam_image", None),
                            "Highlighted zones influencing classifier decision",
                        )

                with tabs[2]:
                    y1, y2 = st.columns(2, gap="large")
                    with y1:
                        render_image_or_placeholder(
                            "Error Level Analysis",
                            getattr(report, "ela_image", None),
                            "Higher contrast may suggest recompression inconsistency",
                        )
                    with y2:
                        render_image_or_placeholder(
                            "TruFor Localization Heatmap",
                            getattr(report, "trufor_heatmap", None),
                            "Brighter areas may indicate manipulated regions",
                        )

                with tabs[3]:
                    meta = getattr(report, "metadata", {}) or {}
                    q1, q2, q3 = st.columns(3)
                    q1.metric("File Size", f"{safe_value(meta.get('file_size_kb', file_size_kb))} KB")
                    q2.metric("Format", safe_value(meta.get('format', suffix.replace('.', '').upper())))
                    q3.metric("Metadata Anomaly Score", safe_value(meta.get('anomaly_score', 0)))

                    st.markdown("<br>", unsafe_allow_html=True)
                    left_meta, right_meta = st.columns([1.1, 0.9], gap="large")

                    with left_meta:
                        st.markdown('<div class="panel-title">Metadata Findings</div>', unsafe_allow_html=True)
                        anomalies = meta.get("anomalies", [])
                        if anomalies:
                            for idx, item in enumerate(anomalies, start=1):
                                st.warning(f"{idx}. {item}")
                        else:
                            st.success("No metadata anomalies detected.")

                        st.markdown("<br>", unsafe_allow_html=True)
                        st.markdown('<div class="panel-title">Steganography Review</div>', unsafe_allow_html=True)
                        if getattr(report, "stegano_flag", False):
                            st.error(f"Hidden-data suspicion detected. {safe_value(getattr(report, 'stegano_details', ''))}")
                        else:
                            st.success(f"No hidden-data indicator detected. {safe_value(getattr(report, 'stegano_details', ''))}")

                        if getattr(report, "lsb_image", None) is not None:
                            st.image(report.lsb_image, caption="LSB bit-plane visualization", use_container_width=True)

                    with right_meta:
                        st.markdown('<div class="panel-title">Cryptographic Integrity</div>', unsafe_allow_html=True)
                        st.markdown('<div class="small-label">MD5</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="mono">{safe_value(meta.get("md5"))}</div>', unsafe_allow_html=True)
                        st.markdown('<div class="small-label" style="margin-top:16px;">SHA-256</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="mono">{safe_value(meta.get("sha256"))}</div>', unsafe_allow_html=True)

                with tabs[4]:
                    st.markdown('<div class="panel-title">Export Forensic Report</div>', unsafe_allow_html=True)
                    st.markdown('<div class="panel-subtitle">Generate a downloadable PDF containing verdict, scores, explainability outputs, metadata findings, and integrity hashes.</div>', unsafe_allow_html=True)

                    reports_dir = os.path.join(os.getcwd(), "outputs", "reports")
                    os.makedirs(reports_dir, exist_ok=True)
                    pdf_path = os.path.join(reports_dir, f"forensic_report_{Path(uploaded.name).stem}.pdf")

                    try:
                        generate_pdf_report(report, pdf_path)
                        with open(pdf_path, "rb") as f:
                            st.download_button(
                                label="Download PDF Report",
                                data=f,
                                file_name=f"forensic_report_{uploaded.name}.pdf",
                                mime="application/pdf",
                                use_container_width=True,
                            )
                        st.success("PDF report generated successfully.")
                    except Exception as e:
                        st.error(f"PDF generation failed: {e}")

    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
else:
    st.info("Upload an image to start building the forensic case view.")
