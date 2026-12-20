"""
Live emotion demo - multi-face version of our emotion_app.py.
Works with the SAME model and labels as before (emotion_model_final.keras + emotion_labels.json).

What changed vs the old version:
  1. Every face gets an emotion (the old code kept only the biggest face).
  2. Friendlier detector settings: smaller and farther faces are found (minSize 80 -> 40).
  3. Detection runs on a contrast-equalized image, so dim lighting works better.
  4. All faces are predicted in ONE batch, normal + mirrored, then averaged (test-time augmentation).
  5. Each face keeps its OWN smoothing memory, so two people's results never get mixed.

Keys: q = quit, s = save a screenshot.
"""
import json
import os
import time
from collections import deque

import cv2
import numpy as np
import tensorflow as tf

MODEL_FILE = "emotion_model_final.keras"
LABELS_FILE = "emotion_labels.json"
SMOOTHING = 8          # frames averaged per face; higher = steadier but slower to react
CAMERA_INDEX = 0       # try 1 if the wrong or no camera opens

# Face detector settings
SCALE_FACTOR = 1.1     # smaller = checks more face sizes (was 1.2)
MIN_NEIGHBORS = 5      # lower = finds more faces but more false boxes
MIN_FACE = 40          # smallest face in pixels (was 80, which hid people further back)
USE_MIRROR_TTA = True  # average the prediction of the face and its mirror image
MAX_MISSED = 5         # frames a face may vanish (blink, turn) before we forget it

# Colors are BGR (OpenCV order)
COLORS = {
    "angry": (0, 0, 255), "disgust": (0, 140, 0), "fear": (180, 0, 180),
    "happy": (0, 220, 0), "neutral": (200, 200, 200),
    "sad": (255, 120, 0), "surprise": (0, 215, 255),
}


# ---------------------------------------------------------------- loading
def load_everything():
    for f in (MODEL_FILE, LABELS_FILE):
        if not os.path.exists(f):
            raise SystemExit(f"Missing file: {f}\nPut it in the same folder as this script "
                             f"(current folder: {os.getcwd()})")
    model = tf.keras.models.load_model(MODEL_FILE)
    with open(LABELS_FILE) as fh:
        labels = json.load(fh)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise SystemExit("Could not load the face detector. "
                         "Reinstall: python -m pip install opencv-python")
    return model, labels, detector


# ---------------------------------------------------------------- per-frame steps
def detect_faces(detector, gray):
    """Return a list of (x, y, w, h) boxes for EVERY face found."""
    eq = cv2.equalizeHist(gray)  # only for finding faces; the model still sees the normal gray face
    faces = detector.detectMultiScale(eq, scaleFactor=SCALE_FACTOR,
                                      minNeighbors=MIN_NEIGHBORS, minSize=(MIN_FACE, MIN_FACE))
    return [tuple(int(v) for v in f) for f in faces]


def prepare_face(gray, box):
    """Crop exactly like before: the detector box, resized to 48x48, scaled to 0-1."""
    x, y, w, h = box
    face = cv2.resize(gray[y:y + h, x:x + w], (48, 48), interpolation=cv2.INTER_AREA)
    return face.astype("float32") / 255.0                  # same as training


def predict_faces(model, faces48):
    """Predict all faces at once. Returns an array of shape (number_of_faces, 7)."""
    batch = np.stack(faces48)[..., None]                    # (N, 48, 48, 1)
    probs = model(batch, training=False).numpy()
    if USE_MIRROR_TTA:
        mirrored = batch[:, :, ::-1, :]                     # flip left-right
        probs = (probs + model(mirrored, training=False).numpy()) / 2
    return probs


class FaceTracker:
    """Gives each person their own smoothing memory, by matching each box
    to the nearest box from the previous frames."""

    def __init__(self):
        self.tracks = []    # each: {"box", "recent" (deque of probs), "missed"}

    def update(self, boxes, probs):
        used = set()
        for box, p in zip(boxes, probs):
            x, y, w, h = box
            cx, cy = x + w / 2, y + h / 2
            best, best_dist = None, 0.75 * w     # must be within 3/4 of a face width
            for i, t in enumerate(self.tracks):
                if i in used:
                    continue
                tx, ty, tw, th = t["box"]
                dist = np.hypot(cx - (tx + tw / 2), cy - (ty + th / 2))
                if dist < best_dist:
                    best, best_dist = i, dist
            if best is None:                     # a new person entered
                self.tracks.append({"box": box, "recent": deque([p], maxlen=SMOOTHING), "missed": 0})
                used.add(len(self.tracks) - 1)
            else:                                # same person as before
                t = self.tracks[best]
                t["box"], t["missed"] = box, 0
                t["recent"].append(p)
                used.add(best)
        for i, t in enumerate(self.tracks):
            if i not in used:
                t["missed"] += 1
        self.tracks = [t for t in self.tracks if t["missed"] <= MAX_MISSED]

    def visible(self):
        """(box, averaged probabilities) for faces seen in this frame."""
        return [(t["box"], np.mean(t["recent"], axis=0)) for t in self.tracks if t["missed"] == 0]


def draw_face(frame, box, avg, labels):
    x, y, w, h = box
    best = int(avg.argmax())
    name = labels[best]
    color = COLORS.get(name, (0, 255, 0))
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, f"{name} {avg[best] * 100:.0f}%", (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)


def draw_bars(frame, avg, labels):
    """Probability bars in the top-left corner (for the biggest face)."""
    for i, (lab, p) in enumerate(zip(labels, avg)):
        y0 = 10 + i * 24
        cv2.rectangle(frame, (10, y0), (10 + int(p * 150), y0 + 16), COLORS.get(lab, (0, 255, 0)), -1)
        cv2.putText(frame, f"{lab} {p * 100:.0f}%", (165, y0 + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


# ---------------------------------------------------------------- main loop
def main():
    model, labels, detector = load_everything()
    print("Labels:", labels)

    cam = cv2.VideoCapture(CAMERA_INDEX)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam. Close Zoom/Teams, or change CAMERA_INDEX to 1.")

    tracker = FaceTracker()
    last_time, fps, shot_count = time.time(), 0.0, 0
    print("Running. Press q to quit, s to save a screenshot.")

    while True:
        ok, frame = cam.read()
        if not ok:
            print("Could not read from the webcam")
            break

        frame = cv2.flip(frame, 1)                       # mirror view, like a selfie
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = detect_faces(detector, gray)

        if boxes:
            probs = predict_faces(model, [prepare_face(gray, b) for b in boxes])
            tracker.update(boxes, probs)
        else:
            tracker.update([], [])

        shown = tracker.visible()
        if shown:
            for box, avg in shown:
                draw_face(frame, box, avg, labels)
            biggest = max(shown, key=lambda s: s[0][2] * s[0][3])
            draw_bars(frame, biggest[1], labels)
        else:
            cv2.putText(frame, "No face found - face the light", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_time, 1e-6))
        last_time = now
        cv2.putText(frame, f"{fps:.0f} FPS  |  faces: {len(shown)}", (frame.shape[1] - 230, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Emotion demo (q = quit, s = screenshot)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            shot_count += 1
            cv2.imwrite(f"screenshot_{shot_count}.png", frame)
            print(f"Saved screenshot_{shot_count}.png")

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
