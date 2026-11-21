"""Test MediaPipe landmark structure with a real face image."""
import sys
sys.path.insert(0, r"C:\Users\44784\IdeaProjects\hackathon 1\backend")

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import io
import base64

# Import the actual llm_service module
from llm_service import FaceAnalyzer, to_pixels, NoFaceDetectedError

# Create a test image with a face-like pattern (skin tone with darker areas for eyes/mouth)
img = Image.new('RGB', (400, 400), (210, 180, 150))
pixels = img.load()
# Draw two dark circles for eyes
for x in range(140, 180):
    for y in range(140, 170):
        if (x-160)**2 + (y-155)**2 < 30**2:
            pixels[x, y] = (50, 50, 50)
for x in range(220, 260):
    for y in range(140, 170):
        if (x-240)**2 + (y-155)**2 < 30**2:
            pixels[x, y] = (50, 50, 50)
# Draw a dark oval for mouth
for x in range(170, 230):
    for y in range(250, 280):
        if ((x-200)/30)**2 + ((y-265)/15)**2 < 1:
            pixels[x, y] = (150, 80, 80)

# Convert to BGR for OpenCV
img_arr = np.array(img)
bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR)

# Test the FaceAnalyzer
try:
    analyzer = FaceAnalyzer()
    result = analyzer.analyze(bgr)
    print("SUCCESS!")
    print("Face attributes:", result)
except NoFaceDetectedError as e:
    print(f"No face detected: {e}")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
