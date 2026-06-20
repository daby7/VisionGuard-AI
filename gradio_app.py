"""
gradio_app.py — VisionGuard AI
Gradio Blocks dashboard for YOLOv8 people detection, tracking, and face blur.
Run with: python gradio_app.py
"""

import os
import gradio as gr
from processor import process_video

# ─── Theme ────────────────────────────────────────────────────────────────────
theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="blue",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
CSS = """
/* ── Global font ──────────────────────────────────────────────────── */
* { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }

/* ── Hero ──────────────────────────────────────────────────────────── */
.vg-hero {
    background: linear-gradient(135deg, #060B14 0%, #0D1829 40%, #060B14 100%);
    border: 1px solid rgba(74,158,255,0.15);
    border-radius: 18px;
    padding: 56px 48px 48px;
    margin-bottom: 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.vg-hero::before {
    content: '';
    position: absolute;
    top: -80px; left: 50%; transform: translateX(-50%);
    width: 600px; height: 300px;
    background: radial-gradient(ellipse, rgba(74,158,255,0.14) 0%, transparent 70%);
    pointer-events: none;
}
.vg-hero::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(74,158,255,0.3), transparent);
}
.vg-hero h1 {
    font-size: 2.9rem;
    font-weight: 800;
    color: #F0F6FF;
    margin: 0 0 14px;
    letter-spacing: -0.025em;
    position: relative;
}
.vg-hero h1 span { color: #4A9EFF; }
.vg-hero p {
    font-size: 1.05rem;
    color: #7D8FA3;
    margin: 0 auto 28px;
    max-width: 560px;
    line-height: 1.7;
    position: relative;
}
.vg-badge {
    display: inline-block;
    background: rgba(74,158,255,0.08);
    color: #4A9EFF;
    border: 1px solid rgba(74,158,255,0.22);
    border-radius: 999px;
    padding: 5px 15px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin: 0 4px;
    position: relative;
}

/* ── Section heading ───────────────────────────────────────────────── */
.vg-heading {
    font-size: 0.7rem;
    font-weight: 800;
    color: #4A9EFF;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin: 0 0 16px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.vg-heading::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(74,158,255,0.25), transparent);
}

/* ── Video labels ──────────────────────────────────────────────────── */
.vg-vid-label {
    font-size: 0.67rem;
    font-weight: 800;
    color: #8B949E;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    text-align: center;
    padding: 8px 0;
    margin-bottom: 6px;
    border-bottom: 1px solid rgba(74,158,255,0.12);
}

/* ── Metric cards ──────────────────────────────────────────────────── */
.vg-metrics-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin: 14px 0 6px;
}
.vg-metric-card {
    background: linear-gradient(160deg, #10161F 0%, #141C28 100%);
    border: 1px solid rgba(74,158,255,0.12);
    border-radius: 12px;
    padding: 18px 10px;
    text-align: center;
    transition: border-color 0.25s, transform 0.2s;
}
.vg-metric-card:hover {
    border-color: rgba(74,158,255,0.35);
    transform: translateY(-2px);
}
.vg-metric-icon { font-size: 1.2rem; margin-bottom: 8px; }
.vg-metric-value {
    font-size: 1.75rem;
    font-weight: 800;
    background: linear-gradient(135deg, #4A9EFF, #7CB9FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
    margin-bottom: 7px;
}
.vg-metric-label {
    font-size: 0.62rem;
    color: #7D8FA3;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ── Dark section wrapper ──────────────────────────────────────────── */
.vg-section {
    background: linear-gradient(180deg, #080D16 0%, #0B1220 100%);
    border: 1px solid rgba(74,158,255,0.1);
    border-radius: 16px;
    padding: 28px 32px;
    margin: 20px 0;
    position: relative;
    overflow: hidden;
}
.vg-section::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(74,158,255,0.25), transparent);
}
.vg-section-title {
    font-size: 0.72rem;
    font-weight: 800;
    color: #4A9EFF;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin: 0 0 20px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.vg-section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(74,158,255,0.25), transparent);
}

/* ── Pipeline ──────────────────────────────────────────────────────── */
.vg-pipeline {
    display: flex;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
    gap: 0;
}
.vg-pipeline-step {
    background: rgba(74,158,255,0.05);
    border: 1px solid rgba(74,158,255,0.15);
    border-radius: 10px;
    padding: 13px 14px;
    text-align: center;
    min-width: 85px;
    transition: border-color 0.2s, background 0.2s;
}
.vg-pipeline-step:hover {
    background: rgba(74,158,255,0.1);
    border-color: rgba(74,158,255,0.35);
}
.vg-pipeline-step .step-icon { font-size: 1.2rem; display: block; margin-bottom: 5px; }
.vg-pipeline-step .step-label {
    font-size: 0.6rem;
    color: #7D8FA3;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    line-height: 1.4;
}
.vg-pipeline-arrow { color: rgba(74,158,255,0.35); font-size: 0.9rem; padding: 0 4px; }

/* ── Challenge cards ───────────────────────────────────────────────── */
.vg-challenges {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
}
.vg-challenge-card {
    background: rgba(74,158,255,0.03);
    border: 1px solid rgba(74,158,255,0.1);
    border-left: 3px solid rgba(74,158,255,0.4);
    border-radius: 10px;
    padding: 16px;
    transition: border-color 0.2s;
}
.vg-challenge-card:hover { border-color: rgba(74,158,255,0.35); }
.vg-challenge-card .ch-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #D0DBE8;
    margin-bottom: 6px;
}
.vg-challenge-card .ch-body {
    font-size: 0.76rem;
    color: #7D8FA3;
    line-height: 1.6;
}

/* ── Empty / error state ───────────────────────────────────────────── */
.vg-status {
    background: rgba(74,158,255,0.04);
    border: 1px dashed rgba(74,158,255,0.2);
    border-radius: 12px;
    padding: 28px;
    text-align: center;
    color: #7D8FA3;
    font-size: 0.88rem;
    line-height: 1.6;
}

/* ── Footer ────────────────────────────────────────────────────────── */
.vg-footer {
    text-align: center;
    padding: 32px 0 18px;
    color: #2D3748;
    font-size: 0.72rem;
    letter-spacing: 0.05em;
}
.vg-footer a { color: #4A9EFF; text-decoration: none; }
"""

# ─── Static HTML ──────────────────────────────────────────────────────────────

HERO_HTML = """
<div class="vg-hero">
    <h1>👁️ VisionGuard <span>AI</span></h1>
    <p>YOLOv8 people detection, tracking, counting, and<br>privacy-preserving face blur — in your browser.</p>
    <div>
        <span class="vg-badge">YOLOv8</span>
        <span class="vg-badge">ByteTrack</span>
        <span class="vg-badge">Privacy AI</span>
        <span class="vg-badge">OpenCV</span>
    </div>
</div>
"""

PIPELINE_HTML = """
<div class="vg-section">
    <div class="vg-section-title">🔬 AI Pipeline</div>
    <div class="vg-pipeline">
        <div class="vg-pipeline-step"><span class="step-icon">📤</span><span class="step-label">Upload<br>Video</span></div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step"><span class="step-icon">🧠</span><span class="step-label">YOLO<br>Detection</span></div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step"><span class="step-icon">🎯</span><span class="step-label">Person<br>Filter</span></div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step"><span class="step-icon">🔗</span><span class="step-label">ByteTrack<br>Tracking</span></div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step"><span class="step-icon">🔒</span><span class="step-label">Privacy<br>Blur</span></div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step"><span class="step-icon">🎬</span><span class="step-label">Output<br>Video</span></div>
        <span class="vg-pipeline-arrow">→</span>
        <div class="vg-pipeline-step"><span class="step-icon">📊</span><span class="step-label">Analytics<br>Report</span></div>
    </div>
</div>
"""

CHALLENGES_HTML = """
<div class="vg-section">
    <div class="vg-section-title">⚠️ Production Challenges</div>
    <div class="vg-challenges">
        <div class="vg-challenge-card">
            <div class="ch-title">🌑 Poor Lighting</div>
            <div class="ch-body">Low-light scenes reduce detection accuracy. Lower confidence or use a larger model (yolov8s, yolov8m).</div>
        </div>
        <div class="vg-challenge-card">
            <div class="ch-title">🫣 Occlusion</div>
            <div class="ch-body">Overlapping people cause missed detections or ID switches. ByteTrack re-associates but degrades in dense crowds.</div>
        </div>
        <div class="vg-challenge-card">
            <div class="ch-title">💨 Motion Blur</div>
            <div class="ch-body">Fast movement blurs bounding boundaries. Higher frame rates or motion-aware preprocessing reduces the impact.</div>
        </div>
        <div class="vg-challenge-card">
            <div class="ch-title">⚠️ False Positives</div>
            <div class="ch-body">Silhouette-like objects may be detected as people. Raise confidence or fine-tune on domain-specific footage.</div>
        </div>
        <div class="vg-challenge-card">
            <div class="ch-title">🖥️ CPU / GPU Performance</div>
            <div class="ch-body">YOLOv8n processes ~8–15 FPS on CPU. A CUDA-capable GPU is strongly recommended for real-time use.</div>
        </div>
        <div class="vg-challenge-card">
            <div class="ch-title">⏱️ Latency</div>
            <div class="ch-body">Latency scales with video length and resolution. For live surveillance, consider stream segmentation or edge deployment.</div>
        </div>
    </div>
</div>
"""

FOOTER_HTML = """
<div class="vg-footer">
    VisionGuard AI &nbsp;·&nbsp; YOLOv8 &nbsp;·&nbsp; ByteTrack &nbsp;·&nbsp; OpenCV &nbsp;·&nbsp; Gradio
</div>
"""

EMPTY_METRICS_HTML = """
<div class="vg-status">
    📊 Process a video to see analytics here.
</div>
"""

# ─── Metric HTML generator ────────────────────────────────────────────────────

def generate_metrics_html(metrics: dict) -> str:
    return f"""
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
    <p style="font-size:0.72rem; color:#7D8FA3; margin:10px 0 0; text-align:right;">
        Saved → <code style="color:#4A9EFF; font-size:0.71rem;">{metrics['output_path']}</code>
    </p>
    """

# ─── Processing function ──────────────────────────────────────────────────────

def run_pipeline(
    video_input,
    confidence: float,
    enable_blur: bool,
    show_ids: bool,
    progress=gr.Progress(),
):
    if video_input is None:
        return None, None, None, EMPTY_METRICS_HTML

    # Normalize path — Gradio versions differ on the returned format
    if isinstance(video_input, dict):
        video_path = video_input.get("name") or video_input.get("path", "")
    else:
        video_path = str(video_input)

    if not os.path.exists(video_path):
        return None, None, None, """
        <div class="vg-status" style="border-color:rgba(239,68,68,0.3);color:#FCA5A5;">
            ❌ Video file not found. Please try uploading again.
        </div>"""

    progress(0.05, desc="Loading YOLOv8 model...")

    try:
        metrics = process_video(
            source_path=video_path,
            confidence=confidence,
            enable_blur=enable_blur,
            show_ids=show_ids,
        )
    except Exception as exc:
        return None, None, None, f"""
        <div class="vg-status" style="border-color:rgba(239,68,68,0.3);color:#FCA5A5;">
            ❌ <strong>Processing failed:</strong> {exc}
        </div>"""

    progress(1.0, desc="Done!")
    output_path = os.path.abspath(metrics["output_path"])

    return (
        video_path,
        output_path,
        output_path,
        generate_metrics_html(metrics),
    )

# ─── Build UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(css=CSS, theme=theme, title="VisionGuard AI") as demo:

    # ── Hero ──────────────────────────────────────────────────────────────
    gr.HTML(HERO_HTML)

    # ── Main row ──────────────────────────────────────────────────────────
    with gr.Row(equal_height=False):

        # Left — controls
        with gr.Column(scale=1, min_width=270):

            gr.HTML('<div class="vg-heading">⚙️ Settings</div>')

            video_input = gr.Video(label="Upload Video")

            confidence = gr.Slider(
                minimum=0.10, maximum=0.95, value=0.40, step=0.05,
                label="Confidence Threshold",
                info="Lower = more detections · Higher = fewer but more certain",
            )
            enable_blur = gr.Checkbox(value=True, label="🔒 Privacy Blur (Face)")
            show_ids    = gr.Checkbox(value=True, label="🔢 Show Tracking IDs")

            process_btn = gr.Button("▶  Process Video", variant="primary", size="lg")

            gr.Markdown("""
---
**Accepted:** MP4, AVI, MOV
**Recommended length:** 5 – 20 sec
**Output:** `output_videos/processed_output.mp4`

---
> 🖥 **Live webcam mode**
> Open a terminal and run:
> `python live.py`
""")

        # Right — output
        with gr.Column(scale=2):

            gr.HTML('<div class="vg-heading">🎬 Results</div>')

            with gr.Row():
                with gr.Column():
                    gr.HTML('<div class="vg-vid-label">🎥 Original</div>')
                    original_out = gr.Video(interactive=False, show_label=False)

                with gr.Column():
                    gr.HTML('<div class="vg-vid-label">✅ Processed Output</div>')
                    processed_out = gr.Video(interactive=False, show_label=False)

            download_out  = gr.File(label="⬇ Download Processed Video")
            metrics_html  = gr.HTML(value=EMPTY_METRICS_HTML)

    # ── AI Pipeline ───────────────────────────────────────────────────────
    gr.HTML(PIPELINE_HTML)

    # ── Production Challenges ─────────────────────────────────────────────
    gr.HTML(CHALLENGES_HTML)

    # ── Footer ────────────────────────────────────────────────────────────
    gr.HTML(FOOTER_HTML)

    # ── Wire up ───────────────────────────────────────────────────────────
    process_btn.click(
        fn=run_pipeline,
        inputs=[video_input, confidence, enable_blur, show_ids],
        outputs=[original_out, processed_out, download_out, metrics_html],
    )

# ─── Launch ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(show_error=True)
