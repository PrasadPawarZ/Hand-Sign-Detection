from pathlib import Path
import math
import time

import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector


OFFSET = 20
IMG_SIZE = 300


def _build_crop(frame, bbox):
    x, y, w, h = bbox
    height, width = frame.shape[:2]

    x1 = max(x - OFFSET, 0)
    y1 = max(y - OFFSET, 0)
    x2 = min(x + w + OFFSET, width)
    y2 = min(y + h + OFFSET, height)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    img_white = np.ones((IMG_SIZE, IMG_SIZE, 3), np.uint8) * 255
    aspect_ratio = h / w

    if aspect_ratio > 1:
        k = IMG_SIZE / h
        w_cal = math.ceil(w * k)
        resized = cv2.resize(crop, (w_cal, IMG_SIZE))
        w_gap = math.ceil((IMG_SIZE - w_cal) / 2)
        img_white[0:resized.shape[0], w_gap:w_cal + w_gap] = resized
    else:
        k = IMG_SIZE / w
        h_cal = math.ceil(h * k)
        resized = cv2.resize(crop, (IMG_SIZE, h_cal))
        h_gap = math.ceil((IMG_SIZE - h_cal) / 2)
        img_white[h_gap:h_cal + h_gap, 0:resized.shape[1]] = resized

    return img_white


def capture_samples(label="A", output_dir="data", camera_index=0, max_samples=0):
    output_path = Path(output_dir) / label
    output_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}.")

    detector = HandDetector(maxHands=1)
    counter = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Could not read a frame from the camera.")
                break

            hands, frame = detector.findHands(frame)
            if hands:
                crop = _build_crop(frame, hands[0]["bbox"])
                if crop is not None:
                    cv2.imshow("Crop", crop)

            cv2.imshow("Frame", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            if key == ord("s") and hands:
                crop = _build_crop(frame, hands[0]["bbox"])
                if crop is None:
                    continue

                file_name = output_path / f"image_{int(time.time() * 1000)}.png"
                cv2.imwrite(str(file_name), crop)
                counter += 1
                print(f"Saved {file_name.name} ({counter})")

                if max_samples and counter >= max_samples:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    capture_samples()
