# 👁️ VisionGuard AI

AI-powered people detection, tracking, counting, and privacy-preserving face blur — built with YOLOv8 and ByteTrack.

---

## Features

- **People Detection** — YOLOv8 detects only COCO class 0 (person). All other objects are ignored.
- **Multi-Object Tracking** — ByteTrack assigns a persistent unique ID to each person across frames.
- **Face / Head Blur** — Gaussian blur on the upper 25% of each bounding box for privacy.
- **People Counter** — Real-time count per frame + max, average, and unique totals.
- **Streamlit Dashboard** — Upload a video, process it, view results, download output.
- **Gradio Dashboard** — Alternative modern UI with side-by-side video comparison.
- **Live Webcam Mode** — Real-time detection via webcam using OpenCV.
- **Custom Training** — Fine-tune on your own dataset via `train.py`.

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Object Detection | YOLOv8 (Ultralytics) |
| Multi-Object Tracking | ByteTrack |
| Video Processing | OpenCV |
| Web Dashboard (Option 1) | Streamlit |
| Web Dashboard (Option 2) | Gradio |
| Video Encoding | imageio-ffmpeg (H.264) |
| Dataset Format | COCO (class 0 = person) |

---

## Project Structure

```
VisionGuard AI/
├── app.py                  # Streamlit dashboard
├── gradio_app.py           # Gradio dashboard
├── processor.py            # Core video processing engine
├── live.py                 # Live webcam mode
├── train.py                # Custom model training
├── data.yaml               # Dataset config for training
├── requirements.txt        # Python dependencies
├── setup.bat               # One-click Windows setup
├── README.md
├── models/                 # Place custom model here → models/best.pt
├── input_videos/           # Place input videos here
├── output_videos/          # Processed videos saved here (auto-created)
├── screenshots/            # Demo screenshots
└── dataset/                # Training dataset (not committed)
    ├── images/train/
    ├── images/val/
    ├── labels/train/
    └── labels/val/
```

---

## Installation (Windows)

### Option 1 — One-click setup

Double-click `setup.bat` or run in Terminal:

```bat
setup.bat
```

### Option 2 — Manual

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

> `venv/` is **not** included in this repository. You must create it locally after cloning.

---

## Running the Project

### Streamlit Dashboard

```bash
venv\Scripts\activate
streamlit run app.py
```

Opens at `http://localhost:8501`

### Gradio Dashboard

```bash
venv\Scripts\activate
python gradio_app.py
```

Opens at `http://127.0.0.1:7860`

### Live Webcam Mode

```bash
venv\Scripts\activate
python live.py
```

Press `Q` to quit.

---

## Model

The project uses **YOLOv8n** (`yolov8n.pt`) by default — pretrained on COCO 80 classes, downloaded automatically on first run (~6 MB).

### Using a Custom Model

Place your trained model at:

```
models/best.pt
```

The system automatically uses it instead of `yolov8n.pt`.

> `models/best.pt` is **not** committed to GitHub (large binary). Store it separately (Google Drive, HuggingFace, etc.) and place it manually after cloning.

---

## Training a Custom Model

1. Add images to `dataset/images/train/` and `dataset/images/val/`
2. Add YOLO-format labels to `dataset/labels/train/` and `dataset/labels/val/`
3. Edit `data.yaml` to match your class names
4. Run:

```bash
venv\Scripts\activate
python train.py
```

The best model is saved to `models/best.pt`.

---

## Restore from GitHub

```bash
git clone YOUR_REPOSITORY_URL
cd VisionGuard-AI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app.py
```

Run Gradio:

```bash
python gradio_app.py
```

Run live webcam:

```bash
python live.py
```

> **After cloning:**
> - `venv/` is not included — create it with the commands above.
> - `output_videos/` is not included — created automatically when you process a video.
> - `models/best.pt` is not included — place it manually if you have a custom model.

---

## Output

Processed videos are saved to `output_videos/processed_output.mp4`.

Each processed frame includes:
- Green bounding boxes around detected people
- Unique tracking ID per person (`Person #1`, `Person #2`, ...)
- Face / head blur (upper 25% of bounding box)
- People count overlay
- FPS overlay

---

## Production Challenges

| Challenge | Impact | Mitigation |
|-----------|--------|------------|
| Poor lighting | Missed detections | Lower confidence threshold |
| Occlusion | ID switches | ByteTrack re-association |
| Motion blur | Bounding box jitter | Higher frame rate |
| False positives | Over-counting | Raise confidence threshold |
| CPU performance | Low FPS | Use GPU / smaller model |
| Latency | Real-time lag | Stream segmentation, edge deployment |

---

## Built With

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [ByteTrack](https://github.com/ifzhang/ByteTrack)
- [OpenCV](https://opencv.org/)
- [Streamlit](https://streamlit.io/)
- [Gradio](https://gradio.app/)
