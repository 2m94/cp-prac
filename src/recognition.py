"""
recognition.py
----------------
This file exposes a single function:

    recognize_face(image)

It loads the trained LBPH model and predicts the person's name
based on the face detected in the input image.
"""

import cv2
import json
import numpy as np

# Load LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("embeddings/model.yml")

# Load label → name mapping
labels = json.load(open("embeddings/labels.json"))

# Load Haar cascade for detection
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface.xml")


def recognize_face(image):
    """
    Input: BGR image (OpenCV format)
    Output: Name of the detected person OR "Unknown"
    """

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return "No Face Detected"

    # Use the first detected face
    (x, y, w, h) = faces[0]
    face_region = gray[y:y+h, x:x+w]

    # Predict identity
    id_, confidence = recognizer.predict(face_region)

    # Lower confidence = better match
    if confidence < 65:
        return labels[str(id_)]
    else:
        return "Unknown"
