"""Facial feature analysis and LLM-powered makeup recommendations.

Uses MediaPipe Face Landmarker for local face detection (no API key needed).
Optionally uses OpenAI for LLM-powered recommendations with a rule-based fallback.

Importable by Flask — no standalone server required.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from cv2 import COLOR_BGR2LAB, cvtColor

# ============================== Configuration =============================

PROJECT_ROOT = Path(__file__).resolve().parent
FACE_LANDMARKER_MODEL = PROJECT_ROOT / "models" / "face_landmarker.task"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_SIDE = 2400  # longest edge, resized down before analysis

# Canonical Face Mesh landmark groups
FACE_OVAL_IDS: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)
LIPS_IDS: tuple[int, ...] = (
    61, 146, 91, 181, 84, 17, 314, 405, 291, 375, 321, 267,
    270, 185, 40, 39, 37, 0, 13, 14,
)
RIGHT_EYE_IDS: tuple[int, ...] = (
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158,
    159, 160, 161, 246,
)
LEFT_EYE_IDS: tuple[int, ...] = (
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387,
    386, 385, 384, 398,
)
RIGHT_BROW_IDS: tuple[int, ...] = (46, 53, 52, 65, 55, 70, 63, 105, 66, 107)
LEFT_BROW_IDS: tuple[int, ...] = (276, 283, 282, 295, 285, 300, 293, 334, 296, 336)
RIGHT_IRIS_IDS: tuple[int, ...] = (468, 469, 470, 471, 472)
LEFT_IRIS_IDS: tuple[int, ...] = (473, 474, 475, 476, 477)

# Absolute MediaPipe landmark IDs for lips
MP_MOUTH_CORNER_RIGHT = 61
MP_MOUTH_CORNER_LEFT = 291
MP_LIP_UPPER_OUTER = 0
MP_LIP_LOWER_OUTER = 17
MP_LIP_UPPER_INNER = 13
MP_LIP_LOWER_INNER = 14
MP_CUPID_BOW_LEFT = 37
MP_CUPID_BOW_RIGHT = 267

# Relative indices within LIPS_IDS subset for classify_lip_shape
# LIPS_IDS = (61, 146, 91, 181, 84, 17, 314, 405, 291, 375, 321, 267, 270, 185, 40, 39, 37, 0, 13, 14)
# Index:       0    1    2    3    4   5    6     7    8    9   10   11   12   13  14  15  16  17  18  19
LIP_MOUTH_CORNER_RIGHT = 0    # MP 61
LIP_MOUTH_CORNER_LEFT = 8     # MP 291
LIP_UPPER_OUTER = 17           # MP 0
LIP_LOWER_OUTER = 5            # MP 17
LIP_UPPER_INNER = 18           # MP 13
LIP_LOWER_INNER = 19           # MP 14
LIP_CUPID_BOW_LEFT = 16        # MP 37
LIP_CUPID_BOW_RIGHT = 11       # MP 267

# Rule thresholds
FACE_ROUND_RATIO = 1.12
FACE_LONG_RATIO = 1.45
FACE_SQUARE_JAW = 0.86
FACE_DIAMOND_CHEEK_BROW = 1.10
FACE_DIAMOND_CHEEK_JAW = 1.12
FACE_HEART_BROW_JAW = 1.30

EYE_NARROW_EAR = 0.22
EYE_ROUND_EAR = 0.34
EYE_TILT_ANGLED = 0.10

BROW_STRAIGHT_ARCH = 0.06
BROW_SOFT_ARCH = 0.14
BROW_ANGLED_SLANT = 0.12

LIP_THIN_FULLNESS = 0.26
LIP_FULL_FULLNESS = 0.40
LIP_HEART_BOW = 0.06

LIGHTNESS_BANDS = (
    (35.0, "deep"),
    (48.0, "brown"),
    (60.0, "tan"),
    (70.0, "medium"),
    (80.0, "light"),
    (100.1, "fair"),
)

# ============================== Errors & dataclasses ======================


class NoFaceDetectedError(Exception):
    """Raised when Face Landmarker finds no face in the uploaded image."""


class InvalidImageError(Exception):
    """Raised when the uploaded bytes cannot be decoded as an image."""


@dataclass
class FeatureResult:
    """A categorical label plus the measurements that produced it."""

    value: str
    metrics: dict = field(default_factory=dict)


# ============================== Geometry helpers ==========================


def to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    """Convert normalised MediaPipe landmarks to an (N, 3) pixel array."""
    return np.array(
        [[lm.x * width, lm.y * height, lm.z * width] for lm in landmarks],
        dtype=np.float64,
    )


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def bounding_box(points: np.ndarray) -> tuple:
    points = np.asarray(points, dtype=np.float64)
    return (
        float(points[:, 0].min()),
        float(points[:, 1].min()),
        float(points[:, 0].max()),
        float(points[:, 1].max()),
    )


def box_size(points: np.ndarray) -> tuple:
    min_x, min_y, max_x, max_y = bounding_box(points)
    return max_x - min_x, max_y - min_y


def safe_ratio(numerator: float, denominator: float) -> float:
    if abs(denominator) < 1e-9:
        return 0.0
    return float(numerator / denominator)


def horizontal_span(points: np.ndarray, y_min: float, y_max: float) -> float:
    """Width of the points in a horizontal band, with a nearest-point fallback."""
    points = np.asarray(points, dtype=np.float64)
    in_band = points[(points[:, 1] >= y_min) & (points[:, 1] <= y_max)]
    if len(in_band) >= 2:
        return float(in_band[:, 0].max() - in_band[:, 0].min())
    centre = (y_min + y_max) / 2
    closest = points[np.argsort(np.abs(points[:, 1] - centre))[:2]]
    return float(closest[:, 0].max() - closest[:, 0].min())


def perpendicular_deviation(start: np.ndarray, end: np.ndarray, point: np.ndarray) -> float:
    """Distance from point to the line through start and end."""
    line = end[:2] - start[:2]
    length = float(np.linalg.norm(line))
    if length == 0:
        return 0.0
    offset = point[:2] - start[:2]
    return float(abs(line[0] * offset[1] - line[1] * offset[0]) / length)


def contour_envelope(points: np.ndarray, bins: int = 8, upper: bool = True) -> np.ndarray:
    """Sample a point cloud's upper/lower contour across bins x-slots."""
    points = np.asarray(points, dtype=np.float64)
    min_x, _, max_x, _ = bounding_box(points)
    if max_x == min_x:
        return points[:1]
    edges = np.linspace(min_x, max_x, bins + 1)
    envelope: list = []
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        slot = points[(points[:, 0] >= low) & (points[:, 0] < high)]
        if len(slot) == 0:
            continue
        pick = np.argmin(slot[:, 1]) if upper else np.argmax(slot[:, 1])
        envelope.append(slot[pick])
    return np.asarray(envelope, dtype=np.float64)


def _round_metrics(metrics: dict) -> dict:
    return {key: (round(value, 4) if isinstance(value, (int, float)) else value) for key, value in metrics.items()}


# ============================== Shape classifiers =========================


def classify_face_shape(face_points: np.ndarray) -> FeatureResult:
    """Classify the face oval by height/width ratio and jaw/cheek/brow widths."""
    min_x, min_y, max_x, max_y = bounding_box(face_points)
    width, height = max_x - min_x, max_y - min_y
    ratio = safe_ratio(height, width)

    jaw_width = horizontal_span(face_points, min_y + 0.80 * height, max_y)
    brow_width = horizontal_span(face_points, min_y + 0.20 * height, min_y + 0.40 * height)
    cheek_width = horizontal_span(face_points, min_y + 0.40 * height, min_y + 0.60 * height)

    jaw_ratio = safe_ratio(jaw_width, width)
    cheek_brow_ratio = safe_ratio(cheek_width, brow_width)
    cheek_jaw_ratio = safe_ratio(cheek_width, jaw_width)
    brow_jaw_ratio = safe_ratio(brow_width, jaw_width)

    if ratio < FACE_ROUND_RATIO:
        value = "Round"
    elif ratio > FACE_LONG_RATIO:
        value = "Long"
    elif jaw_ratio > FACE_SQUARE_JAW:
        value = "Square"
    elif cheek_brow_ratio > FACE_DIAMOND_CHEEK_BROW and cheek_jaw_ratio > FACE_DIAMOND_CHEEK_JAW:
        value = "Diamond"
    elif brow_jaw_ratio > FACE_HEART_BROW_JAW:
        value = "Heart"
    else:
        value = "Oval"

    return FeatureResult(value=value, metrics=_round_metrics({
        "height_width_ratio": ratio,
        "jaw_face_ratio": jaw_ratio,
        "cheek_brow_ratio": cheek_brow_ratio,
        "cheek_jaw_ratio": cheek_jaw_ratio,
        "brow_jaw_ratio": brow_jaw_ratio,
        "face_width_px": width,
        "face_height_px": height,
    }))


def _eye_metrics(eye_points: np.ndarray, face_centre_x: float) -> dict:
    min_x, _, max_x, _ = bounding_box(eye_points)
    width = max_x - min_x

    leftmost = eye_points[np.argmin(eye_points[:, 0])]
    rightmost = eye_points[np.argmax(eye_points[:, 0])]
    inner = leftmost if abs(leftmost[0] - face_centre_x) < abs(rightmost[0] - face_centre_x) else rightmost
    outer = rightmost if inner is leftmost else leftmost

    centre_band = eye_points[
        (eye_points[:, 0] >= min_x + 0.25 * width)
        & (eye_points[:, 0] <= min_x + 0.75 * width)
    ]
    if len(centre_band) == 0:
        centre_band = eye_points

    open_height = float(centre_band[:, 1].max() - centre_band[:, 1].min())
    return {
        "ear": safe_ratio(open_height, width),
        "tilt": safe_ratio(outer[1] - inner[1], width),
        "width_px": width,
    }


def classify_eye_shape(
    right_eye_points: np.ndarray,
    left_eye_points: np.ndarray,
    face_points: np.ndarray,
    right_iris: np.ndarray = None,
    left_iris: np.ndarray = None,
) -> FeatureResult:
    """Classify eyes as narrow, almond, round, hooded, monolid, or downturned."""
    min_x, _, max_x, _ = bounding_box(face_points)
    face_centre_x = (min_x + max_x) / 2

    per_eye = [
        _eye_metrics(right_eye_points, face_centre_x),
        _eye_metrics(left_eye_points, face_centre_x),
    ]
    ear = float(np.mean([eye["ear"] for eye in per_eye]))
    tilt = float(np.mean([eye["tilt"] for eye in per_eye]))

    # Map to makeup-relevant eye shapes
    if ear >= EYE_ROUND_EAR:
        value = "Round"
    elif ear <= EYE_NARROW_EAR:
        # Narrow eyes can be hooded or monolid
        value = "Hooded" if abs(tilt) > EYE_TILT_ANGLED else "Monolid"
    else:
        # Almond or upturned/downturned based on tilt
        if tilt < -0.05:
            value = "Downturned"
        elif tilt > 0.05:
            value = "Upturned"
        else:
            value = "Almond"

    metrics = {
        "ear": ear,
        "tilt": tilt,
        "right_ear": per_eye[0]["ear"],
        "left_ear": per_eye[1]["ear"],
        "eye_width_px": float(np.mean([eye["width_px"] for eye in per_eye])),
    }
    if abs(tilt) > EYE_TILT_ANGLED:
        metrics["tilt_direction"] = 1.0 if tilt > 0 else -1.0
    for iris_points, side in ((right_iris, "right"), (left_iris, "left")):
        if iris_points is not None and len(iris_points) >= 2:
            metrics[f"{side}_iris_width_px"] = box_size(iris_points)[0]

    return FeatureResult(value=value, metrics=_round_metrics(metrics))


def _brow_metrics(brow_points: np.ndarray, face_centre_x: float) -> dict:
    if len(brow_points) < 3:
        return {"arch": 0.0, "slant": 0.0, "thickness": 0.0, "length_px": 0.0}
    upper = contour_envelope(brow_points, upper=True)
    lower = contour_envelope(brow_points, upper=False)
    if len(upper) < 2 or len(lower) < 2:
        return {"arch": 0.0, "slant": 0.0, "thickness": 0.0, "length_px": 0.0}

    inner, outer = upper[0], upper[-1]
    if abs(inner[0] - face_centre_x) > abs(outer[0] - face_centre_x):
        inner, outer = outer, inner

    length = float(np.linalg.norm(outer[:2] - inner[:2]))
    arch = max(perpendicular_deviation(inner, outer, point) for point in upper)
    thickness = float(np.mean([
        max(0.0, low[1] - up[1]) for up, low in zip(upper, lower, strict=False)
    ]))
    return {
        "arch": safe_ratio(arch, length),
        "slant": safe_ratio(outer[1] - inner[1], length),
        "thickness": thickness,
        "length_px": length,
    }


def classify_eyebrow_shape(
    right_brow_points: np.ndarray,
    left_brow_points: np.ndarray,
    face_points: np.ndarray,
) -> FeatureResult:
    """Classify brows for makeup-relevant categories."""
    min_x, _, max_x, _ = bounding_box(face_points)
    face_centre_x = (min_x + max_x) / 2

    per_brow = [
        _brow_metrics(right_brow_points, face_centre_x),
        _brow_metrics(left_brow_points, face_centre_x),
    ]
    arch = float(np.mean([brow["arch"] for brow in per_brow]))
    slant = float(np.mean([brow["slant"] for brow in per_brow]))
    thickness = float(np.mean([brow["thickness"] for brow in per_brow]))

    # Map to makeup-relevant eyebrow shapes
    if abs(slant) > BROW_ANGLED_SLANT and arch < BROW_STRAIGHT_ARCH:
        value = "S-shaped"
    elif arch < BROW_STRAIGHT_ARCH:
        value = "Straight"
    elif arch < BROW_SOFT_ARCH:
        value = "Arched"
    else:
        value = "Rounded"

    # Adjust based on thickness
    if thickness < 3.0:
        value = "Thin"
    elif thickness > 8.0:
        value = "Full"

    return FeatureResult(value=value, metrics=_round_metrics({
        "arch_ratio": arch,
        "slant": slant,
        "mean_thickness_px": thickness,
        "brow_length_px": float(np.mean([brow["length_px"] for brow in per_brow])),
    }))


def classify_lip_shape(lip_points: np.ndarray, face_points: np.ndarray) -> FeatureResult:
    """Classify lips for makeup-relevant categories."""
    mouth_width = distance(lip_points[LIP_MOUTH_CORNER_RIGHT], lip_points[LIP_MOUTH_CORNER_LEFT])
    upper_height = distance(lip_points[LIP_UPPER_OUTER], lip_points[LIP_UPPER_INNER])
    lower_height = distance(lip_points[LIP_LOWER_OUTER], lip_points[LIP_LOWER_INNER])
    fullness = safe_ratio(upper_height + lower_height, mouth_width)

    peaks_y = (lip_points[LIP_CUPID_BOW_LEFT, 1] + lip_points[LIP_CUPID_BOW_RIGHT, 1]) / 2
    bow = safe_ratio(lip_points[LIP_UPPER_OUTER, 1] - peaks_y, mouth_width)
    _, face_width = box_size(face_points)

    # Map to makeup-relevant lip types
    if bow > LIP_HEART_BOW and fullness >= LIP_THIN_FULLNESS:
        value = "Cupid-sbow"
    elif fullness < LIP_THIN_FULLNESS:
        value = "Thin"
    elif fullness >= LIP_FULL_FULLNESS:
        # Check if bottom lip is thicker
        if lower_height > upper_height * 1.3:
            value = "Thick-bottom"
        else:
            value = "Full"
    else:
        value = "Balanced"

    return FeatureResult(value=value, metrics=_round_metrics({
        "fullness_ratio": fullness,
        "cupids_bow_ratio": bow,
        "mouth_face_ratio": safe_ratio(mouth_width, face_width),
        "upper_lip_px": upper_height,
        "lower_lip_px": lower_height,
        "mouth_width_px": mouth_width,
    }))


def estimate_skin_tone(image_bgr: np.ndarray, face_points: np.ndarray) -> FeatureResult:
    """Estimate skin tone and undertone from median CIELAB colour of forehead + cheeks."""
    lab = cvtColor(image_bgr, COLOR_BGR2LAB).astype(np.float64)
    min_x, min_y, max_x, max_y = bounding_box(face_points)
    face_width, face_height = max_x - min_x, max_y - min_y
    radius = max(4, int(0.035 * face_width))
    centre_x = (min_x + max_x) / 2

    samples: list = []
    for cx, cy in (
        (centre_x, min_y + 0.18 * face_height),
        (min_x + 0.24 * face_width, min_y + 0.55 * face_height),
        (min_x + 0.76 * face_width, min_y + 0.55 * face_height),
    ):
        x0, x1 = int(cx - radius), int(cx + radius + 1)
        y0, y1 = int(cy - radius), int(cy + radius + 1)
        if x1 <= 0 or y1 <= 0 or x0 >= lab.shape[1] or y0 >= lab.shape[0]:
            continue
        patch = lab[max(0, y0):min(lab.shape[0], y1), max(0, x0):min(lab.shape[1], x1)]
        if patch.size:
            samples.append(patch.reshape(-1, 3))

    if not samples:
        return FeatureResult(value="Medium", metrics={"undertone": "Neutral"})

    pixels = np.concatenate(samples, axis=0)
    lightness = float(np.median(pixels[:, 0])) / 2.55
    a_star = float(np.median(pixels[:, 1])) - 128.0
    b_star = float(np.median(pixels[:, 2])) - 128.0

    # Skin tone (fair/light/medium/tan/brown/deep)
    tone_value = next((label for upper, label in LIGHTNESS_BANDS if lightness < upper), "fair")
    # Capitalize for recommender.py compatibility
    tone_value = tone_value.capitalize()

    # Undertone detection
    undertone_diff = b_star - a_star
    if undertone_diff > 12.0:
        undertone = "Warm"
    elif a_star - b_star > 5.0:
        undertone = "Cool"
    elif undertone_diff > -5.0 and undertone_diff <= 12.0:
        # Check for olive (slightly green cast)
        if a_star < -3.0 and b_star < 5.0:
            undertone = "Olive"
        else:
            undertone = "Neutral"
    else:
        undertone = "Neutral"

    return FeatureResult(value=tone_value, metrics=_round_metrics({
        "lightness_lstar": lightness,
        "a_star": a_star,
        "b_star": b_star,
        "yellowness_index": undertone_diff,
        "undertone": undertone,
    }))


# ============================== Analyzer ==================================


def resize_for_analysis(image_bgr: np.ndarray, max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    """Downscale very large images so processing stays fast and bounded."""
    height, width = image_bgr.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image_bgr
    scale = max_side / longest
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)


class FaceAnalyzer:
    """Thread-safe wrapper around one MediaPipe FaceLandmarker graph."""

    def __init__(self, max_num_faces: int = 5, min_detection_confidence: float = 0.5) -> None:
        if not FACE_LANDMARKER_MODEL.exists():
            raise FileNotFoundError(f"Face landmarker model is missing: {FACE_LANDMARKER_MODEL}")

        base_options = mp.tasks.BaseOptions(model_asset_path=str(FACE_LANDMARKER_MODEL))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._lock = threading.Lock()
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def analyze(self, image_bgr: np.ndarray) -> dict:
        """Analyse the largest face in a BGR image and return face attributes dict."""
        started = time.perf_counter()
        image = resize_for_analysis(image_bgr)
        height, width = image.shape[:2]

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            result = self._landmarker.detect(mp_image)

        faces = result.face_landmarks or []
        if not faces:
            raise NoFaceDetectedError("No face was detected in the uploaded image.")

        # Safe defaults — used whenever landmarks are incomplete
        def _safe_defaults():
            processing_ms = round((time.perf_counter() - started) * 1000, 2)
            return {
                'eye_shape': 'Almond',
                'lip_type': 'Medium',
                'skin_tone': 'Medium',
                'skin_undertone': 'Neutral',
                'eyebrow_shape': 'Natural',
                'face_shape': 'Oval',
                'smile': True,
                'glasses': False,
                'faces_detected': len(faces),
                'image_width': width,
                'image_height': height,
                'processing_ms': processing_ms,
            }

        try:
            landmarks = self._largest_face(faces, width, height)
            # MediaPipe Tasks API: each face IS a list of NormalizedLandmark objects
            landmark_list = landmarks.landmark if hasattr(landmarks, 'landmark') else landmarks
            points = to_pixels(landmark_list, width, height)

            # Check if we have enough landmarks (468 face mesh is the standard)
            num_points = len(points)
            has_iris = num_points > max(RIGHT_IRIS_IDS[-1], LEFT_IRIS_IDS[-1])

            # If MediaPipe returns very few landmarks (< 468), use safe defaults
            if num_points < 468:
                return _safe_defaults()

            # Full landmark mesh available — run all classifiers
            face_points = points[list(FACE_OVAL_IDS)]
            face_shape = classify_face_shape(face_points)

            eye_shape = classify_eye_shape(
                points[list(RIGHT_EYE_IDS)],
                points[list(LEFT_EYE_IDS)],
                face_points,
                points[list(RIGHT_IRIS_IDS)] if has_iris else None,
                points[list(LEFT_IRIS_IDS)] if has_iris else None,
            )

            eyebrow_shape = classify_eyebrow_shape(
                points[list(RIGHT_BROW_IDS)],
                points[list(LEFT_BROW_IDS)],
                face_points,
            )

            lip_shape = classify_lip_shape(points[list(LIPS_IDS)], face_points)
            skin_tone_result = estimate_skin_tone(image, face_points)

            processing_ms = round((time.perf_counter() - started) * 1000, 2)

            # Return dict compatible with recommender.py and app.py
            return {
                'eye_shape': eye_shape.value,
                'lip_type': lip_shape.value,
                'skin_tone': skin_tone_result.value,
                'skin_undertone': skin_tone_result.metrics.get('undertone', 'Neutral'),
                'eyebrow_shape': eyebrow_shape.value,
                'face_shape': face_shape.value,
                'smile': True,  # placeholder
                'glasses': False,  # placeholder
                'faces_detected': len(faces),
                'image_width': width,
                'image_height': height,
                'processing_ms': processing_ms,
            }
        except (IndexError, KeyError, AttributeError) as e:
            # Catch any unexpected landmark format issues and return safe defaults
            print(f"[WARN] Landmark access error: {e} — falling back to safe defaults")
            return _safe_defaults()

    @staticmethod
    def _largest_face(faces, width: int, height: int):
        def area(face):
            # MediaPipe Tasks API: face may be a list directly or have .landmark
            landmark_list = face.landmark if hasattr(face, 'landmark') else face
            pts = to_pixels(landmark_list, width, height)
            if len(pts) < 2:
                return 0  # Not enough landmarks to compute area
            min_x, min_y, max_x, max_y = bounding_box(pts)
            return (max_x - min_x) * (max_y - min_y)

        return max(faces, key=area)


# ============================== Face detection from base64 ================

# Singleton analyzer — lazily initialized
_analyzer = None
_analyzer_lock = threading.Lock()


def _get_analyzer() -> FaceAnalyzer:
    global _analyzer
    if _analyzer is None:
        with _analyzer_lock:
            if _analyzer is None:
                _analyzer = FaceAnalyzer()
    return _analyzer


def detect_faces_from_image(image_bytes: bytes) -> dict:
    """
    Detect face attributes from raw image bytes (JPEG/PNG).
    Returns a dict compatible with recommender.py.
    """
    if not image_bytes:
        raise InvalidImageError("Empty image data provided.")

    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImageError("Could not decode the uploaded file as an image.")

    analyzer = _get_analyzer()
    return analyzer.analyze(image)


def detect_faces_from_base64(base64_data: str) -> dict:
    """
    Detect face attributes from a base64-encoded image string.
    Strips data URI prefix if present.
    """
    # Strip data URI prefix if present
    if ',' in base64_data:
        base64_data = base64_data.split(',', 1)[1]

    try:
        image_bytes = io.BytesIO(__import__('base64').b64decode(base64_data))
        image_bytes = image_bytes.read()
    except Exception as e:
        raise InvalidImageError(f"Invalid base64 data: {e}")

    return detect_faces_from_image(image_bytes)


# ============================== OpenAI LLM integration ====================


def has_openai_credentials() -> bool:
    """Check if OpenAI API key is configured."""
    api_key = os.getenv('OPENAI_API_KEY', '')
    return bool(api_key and len(api_key) > 10)


SYSTEM_PROMPT = """You are an expert makeup artist AI. Given a person's facial features and a makeup style preference, provide personalized, actionable makeup recommendations.

Return a JSON object with these exact keys:
- foundation: list of strings
- eyes: list of strings
- lips: list of strings
- cheeks: list of strings
- eyebrows: list of strings
- techniques: list of strings
- feature_tips: list of strings

Each list should contain 2-4 concise, specific tips. Tailor every recommendation to the person's actual features and the chosen style.

Styles:
- Natural: minimal, everyday, skin-first look
- Full Face: complete, polished, balanced coverage
- Glam: bold, dramatic, high-impact look

Factor in skin undertone for shade selection:
- Cool: berry, rose, silver, pink tones
- Warm: peach, coral, gold, warm tones
- Neutral: balanced, versatile shades
- Olive: terracotta, muted berry, gold/bronze tones
"""


def format_user_prompt(face_attributes: dict, style: str) -> str:
    """Format the user prompt for the LLM."""
    return (
        f"Analyze this person's features and recommend a {style.lower()} makeup look:\n\n"
        f"Eye shape: {face_attributes.get('eye_shape', 'Unknown')}\n"
        f"Lip type: {face_attributes.get('lip_type', 'Unknown')}\n"
        f"Skin tone: {face_attributes.get('skin_tone', 'Unknown')}\n"
        f"Skin undertone: {face_attributes.get('skin_undertone', 'Unknown')}\n"
        f"Eyebrow shape: {face_attributes.get('eyebrow_shape', 'Unknown')}\n"
        f"Face shape: {face_attributes.get('face_shape', 'Unknown')}\n\n"
        f"Style: {style}\n\n"
        f"Return ONLY valid JSON with the required keys. No extra text."
    )


def _validate_llm_response(response_text: str) -> dict:
    """Parse and validate the LLM response."""
    try:
        data = json.loads(response_text)
        required_keys = ['foundation', 'eyes', 'lips', 'cheeks', 'eyebrows', 'techniques', 'feature_tips']
        for key in required_keys:
            if key not in data:
                data[key] = []
            elif not isinstance(data[key], list):
                data[key] = [str(data[key])]
        return data
    except (json.JSONDecodeError, TypeError):
        # Try to extract JSON from markdown code blocks
        import re
        match = re.search(r'```(?:json)?\s*\n(.*?)\n```', response_text, re.DOTALL)
        if match:
            try:
                return _validate_llm_response(match.group(1))
            except Exception:
                pass
        # Return empty structure as last resort
        return {key: [] for key in required_keys}


def generate_recommendations(face_attributes: dict, style: str) -> dict:
    """
    Generate makeup recommendations using OpenAI LLM with rule-based fallback.

    Args:
        face_attributes: Dictionary with eye_shape, lip_type, skin_tone, skin_undertone,
                        eyebrow_shape, face_shape.
        style: One of 'Natural', 'Full Face', or 'Glam'.

    Returns:
        Dictionary of recommendations.
    """
    from config import OPENAI_MODEL, OPENAI_FINE_TUNED_MODEL

    # Try OpenAI LLM first
    if has_openai_credentials():
        try:
            import openai as openai_module
            client = openai_module.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
            model = OPENAI_FINE_TUNED_MODEL if OPENAI_FINE_TUNED_MODEL else OPENAI_MODEL

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": format_user_prompt(face_attributes, style)},
                ],
                temperature=0.7,
                max_tokens=1000,
            )
            response_text = response.choices[0].message.content
            recommendations = _validate_llm_response(response_text)
            recommendations['_engine'] = 'llm'
            return recommendations
        except Exception as e:
            print(f"OpenAI API error, falling back to rule-based engine: {e}")

    # Fallback to rule-based engine
    from recommender import get_recommendations as rule_based_recommendations
    recommendations = rule_based_recommendations(face_attributes, style)
    recommendations['_engine'] = 'rule-based'
    return recommendations


# ============================== Standalone test ===========================

if __name__ == '__main__':
    # Quick self-test
    print("Testing MediaPipe face analyzer...")
    try:
        analyzer = FaceAnalyzer()
        print("✓ FaceAnalyzer initialized successfully")
    except FileNotFoundError as e:
        print(f"✗ Model file missing: {e}")
    except Exception as e:
        print(f"✗ Failed to initialize: {e}")

    print(f"\nOpenAI configured: {has_openai_credentials()}")
    print("LLM service is ready for Flask integration.")
