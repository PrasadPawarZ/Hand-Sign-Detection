# Hand Sign Detection

Hand sign image capture utility built with OpenCV and cvzone.

## What it does

- Opens the webcam
- Detects a hand using `cvzone`
- Crops and normalizes the hand image to `300x300`
- Saves samples into class folders for later training

## Files

- `data.py` - shared capture logic
- `train.py` - capture training images
- `test.py` - capture validation images

## Requirements

- Python 3.10+
- `opencv-python`
- `cvzone`
- `numpy`

## Install

```bash
pip install opencv-python cvzone numpy
```

## Run

Capture training images:

```bash
python train.py --label A
```

Capture validation images:

```bash
python test.py --label A
```

Controls:

- `s` saves the current hand crop
- `q` or `Esc` quits

## Notes

- Generated images are saved under `data/<label>/`.
- The webcam must be available and not in use by another app.

