import argparse
import os
import re
import cv2
import numpy as np
from fast_alpr import ALPR
from logger import PlateLogger


def clean_plate_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def get_ocr_confidence(ocr_obj) -> float:
    conf = getattr(ocr_obj, "confidence", 0.0)
    if isinstance(conf, (list, tuple, np.ndarray)):
        return float(np.mean(conf)) if len(conf) > 0 else 0.0
    return float(conf)


def process_frame(frame: np.ndarray, alpr: ALPR, logger: PlateLogger, source_name: str):
    results = alpr.predict(frame)

    for res in results:
        bbox = res.detection.bounding_box
        x1, y1, x2, y2 = int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2)

        plate_text = ""
        ocr_conf = 0.0
        if res.ocr is not None and res.ocr.text:
            plate_text = clean_plate_text(res.ocr.text)
            ocr_conf = get_ocr_confidence(res.ocr)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if plate_text:
            label = f"{plate_text} ({ocr_conf:.2f})"
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            if len(plate_text) >= 5 and logger.log_plate(plate_text, ocr_conf, source=source_name):
                crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if crop.size > 0:
                    crop_path = os.path.join(logger.output_dir, "crops", f"{plate_text}.jpg")
                    cv2.imwrite(crop_path, crop)

    return frame


def main():
    parser = argparse.ArgumentParser(description="ANPR System (YOLOv9 + ONNX OCR)")
    parser.add_argument(
        "--source",
        type=str,
        default="sample_car.jpg",
        help="Path to image/video file, or '0' for webcam",
    )
    args = parser.parse_args()

    print("[INFO] Loading YOLOv9 plate detector and OCR model (auto-downloads on first run)...")
    alpr = ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-xs-v2-global-model",
    )
    logger = PlateLogger(output_dir="output", cooldown_seconds=10)

    source = 0 if args.source == "0" else args.source
    is_image = isinstance(source, str) and source.lower().endswith(
        (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    )

    if is_image:
        img = cv2.imread(source)
        if img is None:
            raise FileNotFoundError(f"Could not open image: {source}")
        annotated = process_frame(img, alpr, logger, source_name=os.path.basename(source))
        out_img = os.path.join(logger.output_dir, "result_dl.jpg")
        cv2.imwrite(out_img, annotated)
        print(f"[INFO] Annotated image saved to {out_img}")
        cv2.imshow("ANPR - Deep Learning", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        print("[INFO] Processing video... Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated = process_frame(frame, alpr, logger, source_name=str(args.source))
            cv2.imshow("ANPR - Live Feed (Deep Learning)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()