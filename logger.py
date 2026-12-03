import csv
import os
import sqlite3
import time
from datetime import datetime


class PlateLogger:
    def __init__(self, output_dir="output", cooldown_seconds=10):
        self.output_dir = output_dir
        self.cooldown_seconds = cooldown_seconds
        self.recent_plates = {}  # {plate_text: last_logged_timestamp}

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "crops"), exist_ok=True)

        self.csv_path = os.path.join(self.output_dir, "plates_log.csv")
        self.db_path = os.path.join(self.output_dir, "plates.db")

        self._init_csv()
        self._init_db()

    def _init_csv(self):
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Plate_Number", "Confidence", "Source"])

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicle_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    plate_number TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    source TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def should_log(self, plate_text: str) -> bool:
        now = time.time()
        last_seen = self.recent_plates.get(plate_text)
        if last_seen is not None and (now - last_seen) < self.cooldown_seconds:
            return False
        self.recent_plates[plate_text] = now
        return True

    def log_plate(self, plate_text: str, confidence: float, source: str = "image") -> bool:
        if not self.should_log(plate_text):
            return False

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Save to CSV
        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, plate_text, f"{confidence:.2f}", source])

        # Save to SQLite
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO vehicle_logs (timestamp, plate_number, confidence, source)
                VALUES (?, ?, ?, ?)
                """,
                (timestamp, plate_text, round(float(confidence), 2), source),
            )
            conn.commit()

        print(f"[LOGGED] {timestamp} | Plate: {plate_text} | Conf: {confidence:.2f}")
        return True