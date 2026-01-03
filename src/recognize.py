"""
recognize.py
--------------
Live recognition using your webcam.

Loads trained LBPH model and identifies people in real time.
"""

import cv2
from recognition import recognize_face

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface.xml")

camera = cv2.VideoCapture(0)

print("Press 'q' to exit recognition...")

while True:
    ret, frame = camera.read()

    # Run recognition
    name = recognize_face(frame)

    # Display name text on screen
    cv2.putText(frame, name, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow("Live Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
