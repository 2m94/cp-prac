"""
train_model.py
----------------
This file loads all images from dataset/ and trains
an LBPH (Local Binary Patterns Histogram) face recognition model.

The model learns mapping:
    face image → person label

It outputs:
  embeddings/model.yml  → trained LBPH model
  embeddings/labels.json → mapping of labels to names
"""

import cv2
import os
import numpy as np
import json

# LBPH = simple but very accurate algorithm for small datasets
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []      # all face images
labels = []     # numeric labels
label_map = {}  # number → person name

label_id = 0

# Loop through each folder in dataset/
for person in os.listdir("dataset"):
    person_folder = os.path.join("dataset", person)

    label_map[label_id] = person  # assign label

    # Loop through all images in person's folder
    for img_file in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_file)

        # Read grayscale image
        img = cv2.imread(img_path, 0)

        faces.append(img)
        labels.append(label_id)

    label_id += 1

# Convert labels to numpy int
labels = np.array(labels)

# Train LBPH model
recognizer.train(faces, labels)

# Save trained model
os.makedirs("embeddings", exist_ok=True)
recognizer.write("embeddings/model.yml")

# Save label mapping
with open("embeddings/labels.json", "w") as f:
    json.dump(label_map, f)

print("Training complete. Model saved to embeddings/")
