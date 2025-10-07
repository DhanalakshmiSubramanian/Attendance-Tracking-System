"""
recognize_and_attendance.py
Recognize faces in real-time and mark attendance into SQLite database (attendance.db).
Usage: python recognize_and_attendance.py
"""

import cv2
import sqlite3
from datetime import datetime, date
from pathlib import Path
import pandas as pd

CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
MODEL_FILE = "model.yml"
LABELS_FILE = "labels.csv"
DB_FILE = "attendance.db"

def init_db(db_path=DB_FILE):
    """Initialize the SQLite database if not exists."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        date TEXT NOT NULL,
        time TEXT NOT NULL,
        UNIQUE(name, date)
    )
    """)
    conn.commit()
    conn.close()

def load_labels(labels_file=LABELS_FILE):
    mapping = {}
    if not Path(labels_file).exists():
        return mapping
    df = pd.read_csv(labels_file)
    for _, row in df.iterrows():
        mapping[int(row['label'])] = row['name']
    return mapping

def mark_attendance_db(name):
    """Insert attendance record into SQLite DB, preventing duplicates per day."""
    init_db(DB_FILE)
    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M:%S")
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT OR IGNORE INTO attendance (name, date, time) VALUES (?, ?, ?)",
            (name, today, now)
        )
        conn.commit()
        if cur.rowcount > 0:
            print(f"Marked attendance for {name} at {now} on {today}")
    except Exception as e:
        print("Error inserting into DB:", e)
    finally:
        conn.close()

def main():
    labels = load_labels()
    if not labels:
        print("No labels found. Please train the model first (run train_model.py).")
        return

    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(MODEL_FILE)
    except Exception as e:
        print("Could not load model. Make sure model.yml exists. Error:", e)
        return

    face_cascade = cv2.CascadeClassifier(CASCADE)
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting recognition. Press 'q' to quit.")
    while True:
        ret, frame = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            roi_resized = cv2.resize(roi, (200,200))
            label, confidence = recognizer.predict(roi_resized)
            name = labels.get(label, "Unknown")
            if confidence < 60:
                cv2.putText(frame, f"{name} ({confidence:.1f})", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                mark_attendance_db(name)
            else:
                cv2.putText(frame, f"Unknown ({confidence:.1f})", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)

        cv2.imshow("Attendance - Press q to exit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
