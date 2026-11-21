"""Test: simulate MediaPipe returning 20 landmarks and verify the early return works."""
import sys
sys.path.insert(0, r"C:\Users\44784\IdeaProjects\hackathon 1\backend")

import numpy as np

# Simulate what happens in llm_service.py analyze() when MediaPipe returns 20 landmarks
class FakeLandmark:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

# Create 20 fake landmarks (simulating what MediaPipe returns)
landmarks = [FakeLandmark(0.5, 0.5, 0.0) for _ in range(20)]

# Simulate to_pixels()
def to_pixels(landmarks, width, height):
    return np.array(
        [[lm.x * width, lm.y * height, lm.z * width] for lm in landmarks],
        dtype=np.float64,
    )

width, height = 400, 400
points = to_pixels(landmarks, width, height)
num_points = len(points)

print(f"Number of points: {num_points}")
print(f"Points shape: {points.shape}")

# The early return check
if num_points < 468:
    print(f"OK: Early return triggered: {num_points} < 468")
    print("Would return safe defaults: Almond eyes, Medium lips, etc.")
else:
    print("FAIL: Early return NOT triggered!")

# Now test what happens if we DON'T have the early return
# and try to access LIPS_IDS which starts at index 61
LIPS_IDS = (61, 146, 91, 181, 84, 17, 314, 405, 291, 375, 321, 267, 270, 185, 40, 39, 37, 0, 13, 14)
try:
    lip_points = points[list(LIPS_IDS)]
    print(f"Lip points: {lip_points}")
except IndexError as e:
    print(f"ERROR when accessing LIPS_IDS: {e}")
