"""Experiment 0: how does a model "see" a hand?

Opens your webcam, runs MediaPipe's hand landmarker, draws the 21 points per hand,
and shows live coordinates so you can test your predictions.

Run:  python experiments/e000_hand_viewer.py
Keys: q = quit, s = save a snapshot of the current landmarks to data/e000_snapshots.csv
"""

import csv
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
SNAPSHOT_CSV = ROOT / "data" / "e000_snapshots.csv"

# The landmarks we print on screen. All 21 are drawn; these are the ones worth watching.
WATCH = {0: "wrist", 4: "thumb tip", 8: "index tip", 12: "middle tip", 20: "pinky tip"}
CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]


def ensure_model() -> None:
    if MODEL_PATH.exists():
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand landmarker model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def draw_hand(frame, landmarks, color) -> None:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(frame, p, 5 if i in WATCH else 3, color, -1, cv2.LINE_AA)


def put_lines(frame, lines, x, y) -> None:
    for i, text in enumerate(lines):
        yy = y + i * 20
        cv2.putText(frame, text, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def save_snapshot(result, label: str) -> None:
    SNAPSHOT_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not SNAPSHOT_CSV.exists()
    with SNAPSHOT_CSV.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["time", "label", "hand", "landmark", "x", "y", "z", "wx", "wy", "wz"])
        t = time.strftime("%H:%M:%S")
        for hand_i, (lms, wlms) in enumerate(zip(result.hand_landmarks, result.hand_world_landmarks)):
            side = result.handedness[hand_i][0].category_name
            for idx, (lm, wlm) in enumerate(zip(lms, wlms)):
                writer.writerow([t, label, side, idx, lm.x, lm.y, lm.z, wlm.x, wlm.y, wlm.z])
    print(f"Saved snapshot '{label}' to {SNAPSHOT_CSV}")


def main() -> None:
    ensure_model()
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Couldn't open the webcam. Check camera permissions for your terminal.")

    colors = [(80, 200, 255), (120, 255, 120)]
    start = time.monotonic()
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror view, like a selfie camera
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.monotonic() - start) * 1000)
            result = landmarker.detect_for_video(image, timestamp_ms)

            lines = [f"hands detected: {len(result.hand_landmarks)}"]
            for i, lms in enumerate(result.hand_landmarks):
                side = result.handedness[i][0].category_name
                score = result.handedness[i][0].score
                draw_hand(frame, lms, colors[i % 2])
                lines.append(f"--- {side} hand (confidence {score:.2f}) ---")
                for idx, name in WATCH.items():
                    lm = lms[idx]
                    lines.append(f"{name:>10}: x={lm.x:.3f} y={lm.y:.3f} z={lm.z:+.3f}")
            put_lines(frame, lines, 10, 22)
            put_lines(frame, ["q: quit   s: save snapshot"], 10, frame.shape[0] - 12)

            cv2.imshow("Experiment 0 - how a model sees a hand", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and result.hand_landmarks:
                label = input("Label for this snapshot (e.g. 'close', 'far', 'rotated'): ").strip()
                save_snapshot(result, label or "unlabeled")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
