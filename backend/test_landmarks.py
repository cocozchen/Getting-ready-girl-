"""Quick test: check MediaPipe landmark structure and count."""
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

# Create a simple face-like image (skin tone)
img = Image.new('RGB', (400, 400), (210, 180, 150))
img_arr = np.array(img)
bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR)

# Initialize FaceLandmarker
model_path = r"C:\Users\44784\IdeaProjects\hackathon 1\backend\models\face_landmarker.task"
base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.3,
    min_face_presence_confidence=0.3,
    min_tracking_confidence=0.3,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
)

try:
    landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    
    print(f"Result type: {type(result)}")
    print(f"Face landmarks: {result.face_landmarks}")
    print(f"Number of faces: {len(result.face_landmarks)}")
    
    if result.face_landmarks:
        face = result.face_landmarks[0]
        print(f"\nFace type: {type(face)}")
        print(f"Face dir: {[a for a in dir(face) if not a.startswith('_')]}")
        
        if hasattr(face, 'landmark'):
            landmarks = face.landmark
            print(f"\nHas .landmark property: True")
            print(f"Landmark type: {type(landmarks)}")
            print(f"Landmark count: {len(landmarks)}")
            if len(landmarks) > 0:
                lm = landmarks[0]
                print(f"First landmark type: {type(lm)}")
                print(f"First landmark dir: {[a for a in dir(lm) if not a.startswith('_')]}")
                print(f"First landmark: x={lm.x}, y={lm.y}, z={lm.z}")
                print(f"Last 5 landmarks:")
                for i in range(max(0, len(landmarks)-5), len(landmarks)):
                    lm = landmarks[i]
                    print(f"  [{i}]: x={lm.x:.4f}, y={lm.y:.4f}, z={lm.z:.4f}")
        else:
            print(f"\nNo .landmark property!")
            print(f"Is iterable: {hasattr(face, '__iter__')}")
            print(f"Is list: {isinstance(face, list)}")
            print(f"Len: {len(face)}")
            if len(face) > 0:
                first = face[0]
                print(f"First element type: {type(first)}")
                print(f"First element: x={first.x}, y={first.y}, z={first.z}")
    
    landmarker.close()
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
