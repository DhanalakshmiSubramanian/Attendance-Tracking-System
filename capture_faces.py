"""
capture_faces.py
Capture face images for a given employee name and store them in dataset/<name>/
Usage: python capture_faces.py --name "EmployeeName" --count 50
"""

import cv2
import os
import argparse
from pathlib import Path

def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def main(name, count):
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Error: Could not open webcam.")
        return

    save_dir = Path("dataset") / name
    ensure_dir(save_dir)

    print(f"Starting capture for '{name}'. Press 'q' to quit early.")
    captured = 0
    while captured < count:
        ret, frame = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (200, 200))
            file_path = save_dir / f"{name}_{captured+1}.png"
            cv2.imwrite(str(file_path), face_resized)
            captured += 1
            cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)
            cv2.putText(frame, f"Captured: {captured}/{count}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            if captured >= count:
                break
        cv2.imshow("Capture - Press q to exit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"Finished. Images saved to {save_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Employee name (no spaces recommended)")
    parser.add_argument("--count", type=int, default=50, help="Number of face images to capture (default: 50)")
    args = parser.parse_args()
    main(args.name, args.count)
