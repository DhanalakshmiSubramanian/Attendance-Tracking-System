"""
train_model.py
Train an LBPH face recognizer on images stored under dataset/<name>/*.png
Creates model.yml and a labels.csv mapping label -> name.
Usage: python train_model.py
"""

import cv2
import numpy as np
from pathlib import Path
import os
import csv

def read_images_and_labels(dataset_path="dataset"):
    dataset = Path(dataset_path)
    label_ids = {}
    current_id = 0
    y = []
    x = []
    for person_dir in sorted(dataset.iterdir()):
        if not person_dir.is_dir():
            continue
        name = person_dir.name
        if name not in label_ids:
            label_ids[name] = current_id
            current_id += 1
        label = label_ids[name]
        for img_path in person_dir.glob("*.png"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img_resized = cv2.resize(img, (200,200))
            x.append(img_resized)
            y.append(label)
    return x, y, label_ids

def main():
    x, y, label_ids = read_images_and_labels()
    if not x:
        print("No training images found. Please run capture_faces.py first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    recognizer.train(x, np.array(y))
    recognizer.write("model.yml")
    print("Model trained and saved to model.yml")

    # Save labels mapping
    with open("labels.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "name"])
        for name, lbl in label_ids.items():
            writer.writerow([lbl, name])
    print("Saved label mapping to labels.csv")

if __name__ == "__main__":
    main()
