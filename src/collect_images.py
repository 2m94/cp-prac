"""
collect_images.py
------------------
This script collects images of a person's face using your webcam.
The images will be used later to train the recognition model.
"""

import cv2
import os

# Load Haar Cascade for face detection
# This XML file contains pre-trained data for detecting faces.
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface.xml")

# The name of the person whose images you are collecting
person_name = "mohammed"

# Create folder like: dataset/mohammed
output_folder = f"dataset/{person_name}"
os.makedirs(output_folder, exist_ok=True)

# Open webcam (0 = default laptop/USB camera)
camera = cv2.VideoCapture(0)

image_count = 0  # image counter

print("Press 'q' to stop collecting images...")

while True:
    # Read frame from webcam
    ret, frame = camera.read()

    # Convert to grayscale because Haar Cascades work on grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    # For each detected face:
    for (x, y, w, h) in faces:
        # Crop face region
        face_img = gray[y:y+h, x:x+w]

        # Save face image to dataset/mohammed/
        cv2.imwrite(f"{output_folder}/{image_count}.jpg", face_img)
        image_count += 1

        # Draw rectangle on screen for visual feedback
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Display video feed
    cv2.imshow("Collecting Images", frame)

    # Stop when user presses Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release webcam and close Window
camera.release()
cv2.destroyAllWindows()

print(f"Collection complete. {image_count} images saved to {output_folder}")
