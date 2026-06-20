"""
live.py — VisionGuard AI
Real-time webcam people detection, tracking, and face blur.
Run with: python live.py
Press Q to quit.
"""

import os
import time
import cv2
import numpy as np
from typing import Set
from ultralytics import YOLO

# ─── Model loader (mirrors processor.py) ──────────────────────────────────────

CUSTOM_MODEL_PATH = os.path.join("models", "best.pt")
DEFAULT_MODEL_NAME = "yolov8n.pt"


def load_model() -> YOLO:
    if os.path.exists(CUSTOM_MODEL_PATH):
        print(f"[VisionGuard Live] Loading custom model: {CUSTOM_MODEL_PATH}")
        return YOLO(CUSTOM_MODEL_PATH)
    print(f"[VisionGuard Live] Using default model: {DEFAULT_MODEL_NAME}")
    return YOLO(DEFAULT_MODEL_NAME)


# ─── Face / head blur ─────────────────────────────────────────────────────────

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


# ─── Main live loop ───────────────────────────────────────────────────────────

def main():
    model = load_model()

    # CAP_DSHOW avoids the MSMF driver conflict common on Windows
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[VisionGuard Live] Index 0 failed, trying index 1...")
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[VisionGuard Live] ERROR: Cannot open webcam.")
        print("  Make sure a camera is connected and not used by another application.")
        return

    # MJPG codec + fixed resolution prevents cap.read() from hanging on Windows
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("[VisionGuard Live] Webcam opened. Press Q to quit.")

    seen_ids: Set[int] = set()
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[VisionGuard Live] WARNING: Failed to read frame from webcam.")
            break

        # ── Inference ──────────────────────────────────────────────────────
        # Falls back to plain detection if ByteTrack yaml is not found
        try:
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.4,
                classes=[0],
                verbose=False,
            )
        except Exception:
            results = model.predict(
                frame,
                conf=0.4,
                classes=[0],
                verbose=False,
            )

        people_count = 0

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                track_id = int(box.id[0]) if box.id is not None else -1

                people_count += 1
                if track_id != -1:
                    seen_ids.add(track_id)

                # Privacy blur (head region)
                frame = apply_face_blur(frame, x1, y1, x2, y2)

                # Bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Label
                label = f"Person #{track_id}" if track_id != -1 else "Person"
                cv2.putText(
                    frame, label,
                    (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                )

        # ── FPS calculation ────────────────────────────────────────────────
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # ── HUD overlays ───────────────────────────────────────────────────
        cv2.putText(
            frame, f"People: {people_count}",
            (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2,
        )
        cv2.putText(
            frame, f"FPS: {fps:.1f}",
            (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2,
        )
        cv2.putText(
            frame, f"Total Unique IDs: {len(seen_ids)}",
            (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 255), 2,
        )
        cv2.putText(
            frame, "Press Q to quit",
            (12, frame.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1,
        )

        cv2.imshow("VisionGuard AI — Live Webcam", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[VisionGuard Live] Session ended. Total unique people tracked: {len(seen_ids)}")


if __name__ == "__main__":
    main()
