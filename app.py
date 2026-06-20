"""
app.py — VisionGuard AI
Professional Streamlit dashboard for AI-powered people detection, tracking, and face blur.
Run with: streamlit run app.py
"""

import os
import tempfile
import streamlit as st
from processor import process_video

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VisionGuard AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Hero */
.vg-hero {
    background: linear-gradient(135deg, #0D1117 0%, #161B22 50%, #0D1117 100%);
    border: 1px solid #21262D;
    border-radius: 16px;
    padding: 52px 40px 44px;
    margin-bottom: 28px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.vg-hero::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: radial-gradient(ellipse at 50% 0%, rgba(74,158,255,0.09) 0%, transparent 65%);
    pointer-events: none;
}
.vg-hero h1 {
    font-size: 2.8rem;
    font-weight: 800;
    color: #E6EDF3;
    margin: 0 0 14px;
    letter-spacing: -0.02em;
    position: relative;
}
.vg-hero p {
    font-size: 1.05rem;
    color: #8B949E;
    margin: 0 auto 28px;
    max-width: 580px;
    line-height: 1.65;
    position: relative;
}
.vg-badge {
    display: inline-block;
    background: rgba(74,158,255,0.1);
    color: #4A9EFF;
    border: 1px solid rgba(74,158,255,0.28);
    border-radius: 20px;
    padding: 5px 16px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    margin: 0 5px;
    position: relative;
}

/* Sidebar model card */
.vg-model-card {
    background: rgba(74,158,255,0.06);
    border: 1px solid rgba(74,158,255,0.18);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 0.82rem;
    color: #8B949E;
    margin-bottom: 4px;
    line-height: 1.5;
}
.vg-model-card .mc-title {
    color: #4A9EFF;
    font-weight: 700;
    font-size: 0.85rem;
    margin-bottom: 3px;
}

/* Section heading */
.vg-section-heading {
    font-size: 1.1rem;
    font-weight: 700;
    color: #E6EDF3;
    margin: 28px 0 14px;
    padding-bottom: 8px;
    border-bottom: 1px solid #21262D;
}

/* Upload hint bar */
.vg-upload-hint {
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 10px;
    padding: 11px 16px;
    font-size: 0.83rem;
    color: #8B949E;
    margin-bottom: 14px;
}
.vg-upload-hint span { color: #4A9EFF; font-weight: 600; }

/* Video column labels */
.vg-vid-label {
    font-size: 0.78rem;
    font-weight: 700;
    color: #8B949E;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    text-align: center;
    padding: 6px 0 4px;
    margin-bottom: 6px;
    border-bottom: 1px solid #21262D;
}

/* Metric cards grid */
.vg-metrics-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 14px;
    margin: 20px 0 8px;
}
.vg-metric-card {
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 12px;
    padding: 20px 14px;
    text-align: center;
    transition: border-color 0.2s;
}
.vg-metric-card:hover { border-color: rgba(74,158,255,0.45); }
.vg-metric-icon { font-size: 1.4rem; margin-bottom: 8px; }
.vg-metric-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #4A9EFF;
    line-height: 1;
    margin-bottom: 7px;
}
.vg-metric-label {
    font-size: 0.72rem;
    color: #8B949E;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}

/* AI Pipeline */
.vg-pipeline {
    display: flex;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
    gap: 0;
    margin: 20px 0 28px;
    padding: 24px 16px;
    background: #0D1117;
    border: 1px solid #21262D;
    border-radius: 14px;
}
.vg-pipeline-step {
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 10px;
    padding: 14px 16px;
    text-align: center;
    min-width: 98px;
    transition: border-color 0.2s;
}
.vg-pipeline-step:hover { border-color: rgba(74,158,255,0.45); }
.vg-pipeline-step .step-icon { font-size: 1.4rem; display: block; margin-bottom: 6px; }
.vg-pipeline-step .step-label {
    font-size: 0.68rem;
    color: #8B949E;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    line-height: 1.4;
}
.vg-pipeline-arrow { color: #30363D; font-size: 1.1rem; padding: 0 6px; }

/* Detection info cards */
.vg-detect-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin: 16px 0 28px;
}
.vg-detect-card {
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 12px;
    padding: 20px;
}
.vg-detect-card .dc-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #E6EDF3;
    margin-bottom: 8px;
}
.vg-detect-card .dc-body {
    font-size: 0.81rem;
    color: #8B949E;
    line-height: 1.6;
}

/* Challenge cards */
.vg-challenges {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin: 16px 0;
}
.vg-challenge-card {
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 12px;
    padding: 20px;
}
.vg-challenge-card .ch-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #E6EDF3;
    margin-bottom: 8px;
}
.vg-challenge-card .ch-body {
    font-size: 0.81rem;
    color: #8B949E;
    line-height: 1.6;
}

/* Footer */
.vg-footer {
    text-align: center;
    padding: 36px 0 20px;
    color: #484F58;
    font-size: 0.78rem;
    letter-spacing: 0.03em;
}
</style>
""", unsafe_allow_html=True)

# ─── Hero section ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="vg-hero">
    <h1>👁️ VisionGuard AI</h1>
    <p>YOLOv8-powered people detection, tracking, counting, and privacy-preserving face blur.</p>
    <div>
        <span class="vg-badge">YOLOv8</span>
        <span class="vg-badge">ByteTrack</span>
        <span class="vg-badge">Privacy AI</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # Model status card
    custom_exists = os.path.exists(os.path.join("models", "best.pt"))
    if custom_exists:
        st.markdown("""
        <div class="vg-model-card">
            <div class="mc-title">✅ Custom Model Active</div>
            models/best.pt
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="vg-model-card">
            <div class="mc-title">ℹ️ Default Model</div>
            yolov8n.pt (auto-downloaded on first run)
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.40,
        step=0.05,
        help="Lower = more detections (higher false positives). Higher = fewer but more certain.",
    )

    st.markdown("")

    enable_blur = st.toggle(
        "🔒 Privacy Blur (Face)",
        value=True,
        help="Applies Gaussian blur to the upper 25% of each bounding box (head/face region).",
    )

    show_ids = st.toggle(
        "🔢 Show Tracking IDs",
        value=True,
        help="Displays the ByteTrack persistent ID above each detected person.",
    )

    st.markdown("---")
    st.markdown("**📦 Tech Stack**")
    st.markdown(
        "- **YOLOv8** — Object detection  \n"
        "- **ByteTrack** — Multi-object tracking  \n"
        "- **OpenCV** — Video I/O & drawing  \n"
        "- **Streamlit** — Web dashboard  \n"
        "- **COCO class 0** — Person only"
    )

    st.markdown("---")
    st.info(
        "🖥️ **Webcam / Live Mode**  \n"
        "Runs separately in a terminal:  \n"
        "```\npython live.py\n```"
    )

# ─── Session state init ───────────────────────────────────────────────────────
if "metrics" not in st.session_state:
    st.session_state.metrics = None
if "output_path" not in st.session_state:
    st.session_state.output_path = None
if "original_bytes" not in st.session_state:
    st.session_state.original_bytes = None

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_upload, tab_results, tab_tech, tab_about = st.tabs([
    "📤 Upload & Process",
    "🎬 Results",
    "⚙️ Technical Details",
    "ℹ️ About",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Upload & Process
# ══════════════════════════════════════════════════════════════════════════════
with tab_upload:
    st.markdown('<div class="vg-section-heading">Upload Your Video</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="vg-upload-hint">
        <b>Accepted formats:</b> <span>MP4, AVI, MOV</span>
        &nbsp;·&nbsp;
        <b>Recommended length:</b> <span>5–20 seconds</span>
        &nbsp;·&nbsp;
        <b>Best content:</b> Scenes with people walking or standing
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drop a video file or click to browse",
        type=["mp4", "avi", "mov"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        st.success(f"✅ **{uploaded_file.name}** ready to process.")

        col_info, col_btn = st.columns([3, 1])
        with col_info:
            size_mb = uploaded_file.size / (1024 * 1024)
            st.caption(f"File size: {size_mb:.1f} MB  ·  Settings applied: confidence={confidence}, blur={enable_blur}, IDs={show_ids}")
        with col_btn:
            process_clicked = st.button("▶️ Process Video", type="primary", use_container_width=True)

        if process_clicked:
            # Read original bytes for side-by-side comparison later
            original_bytes = uploaded_file.read()
            st.session_state.original_bytes = original_bytes

            # Write to temp file so OpenCV can open it
            suffix = os.path.splitext(uploaded_file.name)[-1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(original_bytes)
                tmp_path = tmp.name

            with st.spinner("⏳ Processing... Running YOLOv8 + ByteTrack on every frame. Please wait."):
                try:
                    metrics = process_video(
                        source_path=tmp_path,
                        confidence=confidence,
                        enable_blur=enable_blur,
                        show_ids=show_ids,
                    )
                    st.session_state.metrics = metrics
                    st.session_state.output_path = metrics["output_path"]
                except Exception as e:
                    st.error(f"❌ Processing failed: {e}")
                    st.stop()
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

            st.success("✅ Done! Switch to the **Results** tab to view the output.")

    else:
        # Empty state placeholder
        st.markdown("""
        <div style="text-align:center; padding:52px 0; color:#484F58;">
            <div style="font-size:3rem;">🎬</div>
            <div style="font-size:1rem; color:#8B949E; margin-top:12px;">No video uploaded yet.</div>
            <div style="font-size:0.83rem; margin-top:6px;">Upload a video above to start the pipeline.</div>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Results
# ══════════════════════════════════════════════════════════════════════════════
with tab_results:
    if st.session_state.metrics is None:
        # No results yet
        st.markdown("""
        <div style="text-align:center; padding:52px 0; color:#484F58;">
            <div style="font-size:3rem;">📊</div>
            <div style="font-size:1rem; color:#8B949E; margin-top:12px;">No results yet.</div>
            <div style="font-size:0.83rem; margin-top:6px;">Go to <b>Upload & Process</b> and run the pipeline first.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        metrics = st.session_state.metrics
        output_path = st.session_state.output_path

        # ── Side-by-side video comparison ─────────────────────────────────
        st.markdown('<div class="vg-section-heading">Video Comparison</div>', unsafe_allow_html=True)

        col_orig, col_proc = st.columns(2)

        with col_orig:
            st.markdown('<div class="vg-vid-label">🎥 Original</div>', unsafe_allow_html=True)
            if st.session_state.original_bytes:
                st.video(st.session_state.original_bytes)

        with col_proc:
            st.markdown('<div class="vg-vid-label">✅ Processed Output</div>', unsafe_allow_html=True)
            if output_path and os.path.exists(output_path):
                with open(output_path, "rb") as f:
                    processed_bytes = f.read()
                st.video(processed_bytes)

        # ── Download button ────────────────────────────────────────────────
        if output_path and os.path.exists(output_path):
            with open(output_path, "rb") as f:
                dl_bytes = f.read()

            col_dl, col_path = st.columns([1, 3])
            with col_dl:
                st.download_button(
                    label="⬇️ Download Processed Video",
                    data=dl_bytes,
                    file_name="visionguard_output.mp4",
                    mime="video/mp4",
                    type="primary",
                    use_container_width=True,
                )
            with col_path:
                st.caption(f"Saved locally at: `{output_path}`")

        # ── Metric cards ──────────────────────────────────────────────────
        st.markdown('<div class="vg-section-heading">Summary Metrics</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="vg-metrics-grid">
            <div class="vg-metric-card">
                <div class="vg-metric-icon">👥</div>
                <div class="vg-metric-value">{metrics['max_count']}</div>
                <div class="vg-metric-label">Max People</div>
            </div>
            <div class="vg-metric-card">
                <div class="vg-metric-icon">📈</div>
                <div class="vg-metric-value">{metrics['avg_count']}</div>
                <div class="vg-metric-label">Avg / Frame</div>
            </div>
            <div class="vg-metric-card">
                <div class="vg-metric-icon">🔢</div>
                <div class="vg-metric-value">{metrics['unique_ids']}</div>
                <div class="vg-metric-label">Unique IDs</div>
            </div>
            <div class="vg-metric-card">
                <div class="vg-metric-icon">⚡</div>
                <div class="vg-metric-value">{metrics['avg_fps']}</div>
                <div class="vg-metric-label">Avg FPS</div>
            </div>
            <div class="vg-metric-card">
                <div class="vg-metric-icon">🎞️</div>
                <div class="vg-metric-value">{metrics['total_frames']}</div>
                <div class="vg-metric-label">Total Frames</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Technical Details
# ══════════════════════════════════════════════════════════════════════════════
with tab_tech:

    # ── AI Pipeline diagram ────────────────────────────────────────────────
    st.markdown('<div class="vg-section-heading">🔬 AI Pipeline</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="vg-pipeline">
        <div class="vg-pipeline-step">
            <span class="step-icon">📤</span>
            <span class="step-label">Upload<br>Video</span>
        </div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step">
            <span class="step-icon">🧠</span>
            <span class="step-label">YOLO<br>Detection</span>
        </div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step">
            <span class="step-icon">🎯</span>
            <span class="step-label">Person<br>Filter</span>
        </div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step">
            <span class="step-icon">🔗</span>
            <span class="step-label">ByteTrack<br>Tracking</span>
        </div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step">
            <span class="step-icon">🔒</span>
            <span class="step-label">Privacy<br>Blur</span>
        </div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step">
            <span class="step-icon">🎬</span>
            <span class="step-label">Output<br>Video</span>
        </div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step">
            <span class="step-icon">📊</span>
            <span class="step-label">Analytics<br>Report</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── What the system detects ────────────────────────────────────────────
    st.markdown('<div class="vg-section-heading">👁️ What the System Detects</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="vg-detect-grid">
        <div class="vg-detect-card">
            <div class="dc-title">🎯 COCO Class 0 — Person Only</div>
            <div class="dc-body">
                YOLOv8 is pretrained on 80 COCO classes. VisionGuard filters strictly to
                class <code>0</code> (person). Cars, animals, furniture, and all other
                objects are ignored at inference time.
            </div>
        </div>
        <div class="vg-detect-card">
            <div class="dc-title">🔒 Privacy Blur (Head Region)</div>
            <div class="dc-body">
                The upper 25% of each bounding box approximates the head and face area.
                A Gaussian blur with a 51×51 kernel is applied to that region —
                no separate face detector is needed.
            </div>
        </div>
        <div class="vg-detect-card">
            <div class="dc-title">🔢 ByteTrack Persistent IDs</div>
            <div class="dc-body">
                ByteTrack assigns a unique integer ID per person and maintains it across
                frames using IoU-based re-association. IDs persist even when someone briefly
                leaves the frame.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Production Challenges ──────────────────────────────────────────────
    st.markdown('<div class="vg-section-heading">⚠️ Production Challenges</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="vg-challenges">
        <div class="vg-challenge-card">
            <div class="ch-title">🌑 Poor Lighting</div>
            <div class="ch-body">
                Low-light scenes reduce detection accuracy significantly.
                Mitigation: lower the confidence threshold, or use a larger model
                (yolov8s / yolov8m) fine-tuned on low-light data.
            </div>
        </div>
        <div class="vg-challenge-card">
            <div class="ch-title">🫣 Occlusion</div>
            <div class="ch-body">
                Overlapping people cause missed detections or ID switches.
                ByteTrack handles re-association, but tracking quality degrades
                in dense, crowded scenes.
            </div>
        </div>
        <div class="vg-challenge-card">
            <div class="ch-title">💨 Motion Blur</div>
            <div class="ch-body">
                Fast movement blurs bounding box boundaries.
                Higher camera frame rates or motion-aware preprocessing
                reduce the impact.
            </div>
        </div>
        <div class="vg-challenge-card">
            <div class="ch-title">⚠️ False Positives</div>
            <div class="ch-body">
                Objects resembling human silhouettes may be detected as people.
                Raise the confidence threshold or fine-tune the model on
                domain-specific footage.
            </div>
        </div>
        <div class="vg-challenge-card">
            <div class="ch-title">🖥️ CPU / GPU Performance</div>
            <div class="ch-body">
                YOLOv8n on CPU processes ~8–15 FPS on a mid-range machine.
                For real-time or high-resolution use, a CUDA-capable GPU
                is strongly recommended.
            </div>
        </div>
        <div class="vg-challenge-card">
            <div class="ch-title">⏱️ Latency</div>
            <div class="ch-body">
                End-to-end latency scales with video length and resolution.
                For live surveillance, consider stream segmentation, edge
                deployment, or model quantization (INT8).
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — About
# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    col_a, col_b = st.columns([2, 1])

    with col_a:
        st.markdown("""
        ## VisionGuard AI

        VisionGuard AI is a privacy-first people detection and tracking system built for
        video analytics. It combines state-of-the-art object detection (YOLOv8) with
        multi-object tracking (ByteTrack) and automatic face blurring for privacy compliance.

        **Use cases:**
        - Retail footfall and traffic analytics
        - Public space occupancy monitoring
        - Security camera integration
        - Computer vision research and portfolio demos

        **Model details:**
        - Base model: `yolov8n.pt` (COCO pretrained, ~6 MB)
        - Custom model: `models/best.pt` (used automatically if present)
        - Detection class: `0` (person) only
        - Tracker: ByteTrack via `bytetrack.yaml`
        - Output: H.264 MP4 (browser-compatible)

        **Live webcam mode:**
        Run `python live.py` in a terminal for real-time detection with the same pipeline.
        Press `Q` to exit.
        """)

    with col_b:
        st.markdown("""
        ### Quick Start

        ```bash
        # Activate virtual environment
        venv\\Scripts\\activate

        # Install dependencies
        pip install -r requirements.txt

        # Run dashboard
        streamlit run app.py

        # Run live webcam mode
        python live.py
        ```

        ### Output Location

        Processed videos are saved to:
        ```
        output_videos/
        └── processed_output.mp4
        ```
        """)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="vg-footer">
    VisionGuard AI &nbsp;·&nbsp; YOLOv8 &nbsp;·&nbsp; ByteTrack &nbsp;·&nbsp; OpenCV &nbsp;·&nbsp; Streamlit
</div>
""", unsafe_allow_html=True)
