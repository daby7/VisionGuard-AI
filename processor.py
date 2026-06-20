"""
processor.py — VisionGuard AI
Core video processing logic: model loading, tracking, face blur, metrics.
"""

import os
import time
import cv2
import numpy as np
import imageio
from typing import Optional, List, Set
from ultralytics import YOLO

CUSTOM_MODEL_PATH = os.path.join("models", "best.pt")
DEFAULT_MODEL_NAME = "yolov8n.pt"
OUTPUT_DIR = "output_videos"
OUTPUT_FILENAME = "processed_output.mp4"


def load_model() -> YOLO:
    if os.path.exists(CUSTOM_MODEL_PATH):
        print(f"[VisionGuard] Loading custom model: {CUSTOM_MODEL_PATH}")
        return YOLO(CUSTOM_MODEL_PATH)
    print(f"[VisionGuard] Custom model not found. Using default: {DEFAULT_MODEL_NAME}")
    return YOLO(DEFAULT_MODEL_NAME)


def apply_face_blur(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    box_height = y2 - y1
    face_y2 = y1 + max(1, int(box_height * 0.25))
    fy1 = max(0, y1)
    fy2 = min(frame.shape[0], face_y2)
    fx1 = max(0, x1)
    fx2 = min(frame.shape[1], x2)
    if fy2 <= fy1 or fx2 <= fx1:
        return frame
    roi = frame[fy1:fy2, fx1:fx2]
    frame[fy1:fy2, fx1:fx2] = cv2.GaussianBlur(roi, (51, 51), 0)
    return frame


def process_video(
    source_path: str,
    confidence: float = 0.4,
    enable_blur: bool = True,
    show_ids: bool = True,
    output_path: Optional[str] = None,
) -> dict:
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Video not found: {source_path}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)

    model = load_model()

    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    # Webcam-recorded clips (e.g. from Gradio) can report unreliable FPS metadata
    # (0, negative, or absurdly high). Clamp to a sane playback range.
    if not (1.0 <= source_fps <= 60.0):
        source_fps = 25.0

    # H.264 via imageio-ffmpeg — produces browser-compatible video for Streamlit
    writer = imageio.get_writer(
        output_path,
        fps=source_fps,
        codec="libx264",
        quality=8,
        macro_block_size=None,
    )

    frame_counts: List[int] = []
    fps_values: List[float] = []
    seen_ids: Set[int] = set()
    total_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_start = time.time()

        try:
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                classes=[0],
                verbose=False,
            )
        except Exception:
            results = model.predict(
                frame,
                conf=confidence,
                classes=[0],
                verbose=False,
            )

        people_in_frame = 0

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                track_id = int(box.id[0]) if box.id is not None else -1

                people_in_frame += 1
                if track_id != -1:
                    seen_ids.add(track_id)

                if enable_blur:
                    frame = apply_face_blur(frame, x1, y1, x2, y2)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                label = f"Person #{track_id}" if (show_ids and track_id != -1) else "Person"
                cv2.putText(
                    frame, label,
                    (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                )

        elapsed = time.time() - t_start
        fps = 1.0 / elapsed if elapsed > 0 else 0.0
        fps_values.append(fps)

        cv2.putText(frame, f"People: {people_in_frame}",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        frame_counts.append(people_in_frame)
        # imageio expects RGB; OpenCV gives BGR
        writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        total_frames += 1

    cap.release()
    writer.close()

    avg_count = float(np.mean(frame_counts)) if frame_counts else 0.0
    max_count = int(max(frame_counts)) if frame_counts else 0
    avg_fps   = float(np.mean(fps_values)) if fps_values else 0.0

    return {
        "max_count":    max_count,
        "avg_count":    round(avg_count, 2),
        "unique_ids":   len(seen_ids),
        "avg_fps":      round(avg_fps, 2),
        "total_frames": total_frames,
        "output_path":  output_path,
    }
