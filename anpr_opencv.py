import argparse
import os
import re
import cv2
import easyocr
import imutils
import numpy as np
from logger import PlateLogger


class ClassicANPR:
    def __init__(self, use_gpu=False):
        print("[INFO] Initializing EasyOCR reader...")
        self.reader = easyocr.Reader(["en"], gpu=use_gpu, model_storage_directory="D:/anpr_project/easyocr_models",
            verbose=False,)

        # Optional Haar Cascade fallback if bundled with OpenCV
        cascade_path = os.path.join(
            getattr(cv2.data, "haarcascades", ""),
            "haarcascade_russian_plate_number.xml",
        )
        self.plate_cascade = (
            cv2.CascadeClassifier(cascade_path) if os.path.exists(cascade_path) else None
        )

    @staticmethod
    def clean_plate_text(text: str) -> str:
        # Keep only uppercase letters and numbers
        cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
        return cleaned

    @staticmethod
    def is_valid_plate(text: str) -> bool:
        # General alphanumeric length check (works for most regions, e.g., 6-10 chars)
        if not (5 <= len(text) <= 11):
            return False
        # Must contain both at least one letter and one digit (filters noise)
        has_letter = any(c.isalpha() for c in text)
        has_digit = any(c.isdigit() for c in text)
        return has_letter and has_digit

    def detect_plate_candidates(self, frame: np.ndarray):
        """
        Returns list of bounding boxes [(x1, y1, x2, y2), ...] using contour detection,
        with Haar Cascade fallback if no contour match is found.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Smooth noise while keeping edges sharp
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)
        edged = cv2.Canny(filtered, 30, 200)

        keypoints = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = imutils.grab_contours(keypoints)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

        boxes = []
        for c in contours:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.018 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = w / float(h) if h > 0 else 0
                area = w * h
                # License plates typically have width > height (aspect ratio ~ 1.8 to 6.0)
                if 1.8 <= aspect_ratio <= 6.0 and area > 1000:
                    boxes.append((x, y, x + w, y + h))
                    break  # Take the strongest rectangular contour

        # Fallback to Haar Cascade if contour method didn't find a plate
        if not boxes and self.plate_cascade is not None:
            detections = self.plate_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 20)
            )
            for (x, y, w, h) in detections:
                boxes.append((x, y, x + w, y + h))

        return boxes

    def read_plate(self, crop: np.ndarray):
        if crop.size == 0:
            return None, 0.0

        # Upscale small crops for better OCR accuracy
        h, w = crop.shape[:2]
        if w < 200:
            scale = 200.0 / max(w, 1)
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        results = self.reader.readtext(
            gray_crop,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            detail=1,
        )

        if not results:
            return None, 0.0

        # Combine multi-part OCR fragments (e.g., two-line plates)
        texts = []
        confidences = []
        for (_, text, conf) in results:
            cleaned = self.clean_plate_text(text)
            if cleaned:
                texts.append(cleaned)
                confidences.append(conf)

        if not texts:
            return None, 0.0

        full_text = "".join(texts)
        avg_conf = sum(confidences) / len(confidences)
        return full_text, avg_conf

    def process_frame(self, frame: np.ndarray, logger: PlateLogger, source_name: str):
        frame = imutils.resize(frame, width=900)
        boxes = self.detect_plate_candidates(frame)

        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            crop = frame[y1:y2, x1:x2]
            plate_text, conf = self.read_plate(crop)

            if plate_text and self.is_valid_plate(plate_text) and conf >= 0.35:
                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{plate_text} ({conf:.2f})"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                if logger.log_plate(plate_text, conf, source=source_name):
                    crop_path = os.path.join(logger.output_dir, "crops", f"{plate_text}.jpg")
                    cv2.imwrite(crop_path, crop)

        return frame


def main():
    parser = argparse.ArgumentParser(description="ANPR System (OpenCV + EasyOCR)")
    parser.add_argument(
        "--source",
        type=str,
        default="sample_car.jpg",
        help="Path to image/video file, or '0' for webcam",
    )
    parser.add_argument("--gpu", action="store_true", help="Enable GPU for EasyOCR")
    args = parser.parse_args()

    anpr = ClassicANPR(use_gpu=args.gpu)
    logger = PlateLogger(output_dir="output", cooldown_seconds=10)

    source = 0 if args.source == "0" else args.source
    is_image = isinstance(source, str) and source.lower().endswith(
        (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    )

    if is_image:
        img = cv2.imread(source)
        if img is None:
            raise FileNotFoundError(f"Could not open image: {source}")
        annotated = anpr.process_frame(img, logger, source_name=os.path.basename(source))
        out_img = os.path.join(logger.output_dir, "result_opencv.jpg")
        cv2.imwrite(out_img, annotated)
        print(f"[INFO] Annotated image saved to {out_img}")
        cv2.imshow("ANPR - OpenCV + EasyOCR", annotated)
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

            annotated = anpr.process_frame(frame, logger, source_name=str(args.source))
            cv2.imshow("ANPR - Live Feed (OpenCV + EasyOCR)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()