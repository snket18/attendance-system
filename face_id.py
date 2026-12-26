# -*- coding: utf-8 -*-
"""
face_id.py  --  Finds and identifies every enrolled student in a frame
======================================================================
YuNet detects faces (including small, distant ones); SFace turns each face
into a 128-number embedding. Two photos of the same person give embeddings
with a high cosine similarity, so nothing has to be trained per class.
"""

import os
import threading

import cv2
import numpy as np

_DIR            = os.path.dirname(os.path.abspath(__file__))
_DETECTOR_PATH  = os.path.join(_DIR, "face_detection_yunet_2023mar.onnx")
_EMBEDDER_PATH  = os.path.join(_DIR, "face_recognition_sface_2021dec.onnx")

DETECT_SCORE     = 0.70
MIN_FACE_WIDTH   = 18      # pixels; smaller faces are counted but not identified
MIN_ENROLL_WIDTH = 100     # pixels; enrollment photos must be close-ups

# Measured on the public LFW photos with 60 enrolled students (4 photos each):
# 98% of faces recognised, no student taken for another, and under 0.1% of
# strangers accepted per look. Attendance also needs several looks in a row.
MATCH_SCORE  = 0.50        # cosine similarity with the student's average embedding
MATCH_MARGIN = 0.05        # lead required over the second-best student


class FaceIdentifier:
    """Detects faces and compares them with the enrolled students."""

    def __init__(self):
        self._detector = cv2.FaceDetectorYN.create(_DETECTOR_PATH, "", (320, 320), DETECT_SCORE)
        self._embedder = cv2.FaceRecognizerSF.create(_EMBEDDER_PATH, "")
        self._lock     = threading.Lock()      # OpenCV networks are not thread-safe

    def detect(self, img: np.ndarray) -> np.ndarray:
        """Return one row per face: x, y, w, h, 5 landmark points, score."""
        with self._lock:
            self._detector.setInputSize((img.shape[1], img.shape[0]))
            _, faces = self._detector.detect(img)
        return faces if faces is not None else np.empty((0, 15), np.float32)

    def embed(self, img: np.ndarray, face: np.ndarray) -> np.ndarray:
        """Return the unit-length embedding of one detected face."""
        with self._lock:
            vec = self._embedder.feature(self._embedder.alignCrop(img, face)).flatten()
        return vec / (np.linalg.norm(vec) + 1e-9)

    def largest_face(self, img: np.ndarray) -> np.ndarray | None:
        return max(self.detect(img), key=lambda f: f[2] * f[3], default=None)

    def thumbnail(self, img: np.ndarray, size: int = 112) -> np.ndarray:
        """Return a square crop around the largest face (or the middle of *img*)."""
        h, w = img.shape[:2]
        face = self.largest_face(img)
        if face is None:
            side, cx, cy = min(h, w), w / 2, h / 2
        else:
            x, y, fw, fh = face[:4]
            side, cx, cy = min(h, w, 1.5 * max(fw, fh)), x + fw / 2, y + fh / 2
        x1 = int(np.clip(cx - side / 2, 0, w - side))
        y1 = int(np.clip(cy - side / 2, 0, h - side))
        crop = img[y1:y1 + int(side), x1:x1 + int(side)]
        return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

    def photo_problem(self, jpg_bytes: bytes) -> str | None:
        """Explain why an enrollment photo is unusable, or return None if it is fine."""
        img = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR) if jpg_bytes else None
        if img is None:
            return "The photo could not be read."
        areas = sorted((float(f[2] * f[3]) for f in self.detect(img)), reverse=True)
        if not areas or areas[0] < MIN_ENROLL_WIDTH ** 2:
            return "No clear face in that photo. Move closer and face the camera."
        if len(areas) > 1 and areas[1] > 0.2 * areas[0]:
            return "More than one person in that photo. Only the student should be in view."
        return None


def match_faces(faces: np.ndarray, students: np.ndarray) -> list[tuple[int | None, float]]:
    """Match every face to at most one student, and every student to at most one face.

    *faces* and *students* hold one unit-length embedding per row. Returns
    (student index or None, best similarity) for each face.
    """
    if len(faces) == 0 or len(students) == 0:
        return [(None, 0.0)] * len(faces)

    scores = faces @ students.T
    result = [(None, float(row.max())) for row in scores]
    taken  = set()
    for i in np.argsort(-scores.max(axis=1)):           # most certain faces first
        ranked = np.sort(scores[i])[::-1]
        clear  = len(ranked) == 1 or ranked[0] - ranked[1] >= MATCH_MARGIN
        best   = int(scores[i].argmax())
        if ranked[0] >= MATCH_SCORE and clear and best not in taken:
            taken.add(best)
            result[i] = (best, float(ranked[0]))
    return result
