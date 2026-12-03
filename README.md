# Automated Number Plate Recognition (ANPR) System

A Python-based ANPR system that detects vehicle license plates from images, videos, or live webcam feeds, extracts the plate text using OCR, and logs detections to CSV and SQLite.

## Features
- Real-time license plate detection & OCR (`YOLOv9` + `ONNX` via `fast-alpr`)
- Alternative classic Computer Vision pipeline (`OpenCV` + `EasyOCR`)
- Automatic logging to `output/plates_log.csv` and `output/plates.db` (SQLite)
- Duplicate-frame cooldown filter for video/webcam streams
- Saves cropped plate snapshots in `output/crops/`

## Setup & Usage
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python anpr_deep_learning.py --source sample_car.png