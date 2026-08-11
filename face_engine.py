"""
face_engine.py — Deep face recognition using OpenCV SFace + YuNet.

Replaces the old LBPH recognizer. SFace produces a 128-dimensional embedding
per face; two faces are the "same person" when the cosine similarity between
their embeddings is high. This generalises across lighting / pose / expression
far better than LBPH, so an enrolled student is recognised on any later day
without re-enrolling.
"""

import os
import cv2
import numpy as np

_DIR      = os.path.dirname(__file__)
_DET_PATH = os.path.join(_DIR, "models", "face_detection_yunet_2023mar.onnx")
_REC_PATH = os.path.join(_DIR, "models", "face_recognition_sface_2021dec.onnx")

# OpenCV's recommended same-identity cosine threshold for SFace is 0.363.
# Higher = stricter. We use 0.40 to avoid false matches (e.g. everyone
# matching one enrolled student) — a genuine match usually scores 0.5+.
COSINE_THRESHOLD = 0.40

# A match is only accepted if the top student beats the runner-up student by
# at least this cosine margin. Prevents "everyone is X" when a face scores
# similarly against two enrolled identities.
MARGIN = 0.06


class FaceEngine:
    """Singleton wrapper around YuNet (detection) + SFace (recognition)."""

    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            _DET_PATH, "", (320, 320),
            score_threshold=0.6, nms_threshold=0.3, top_k=5000)
        self.recognizer = cv2.FaceRecognizerSF.create(_REC_PATH, "")
        print("[face_engine] SFace + YuNet loaded.")

    def detect(self, bgr):
        """Return Nx15 face array (or None). Cols 0-3 = x,y,w,h."""
        h, w = bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(bgr)
        return faces

    def largest_face(self, faces):
        if faces is None or len(faces) == 0:
            return None
        idx = int(np.argmax(faces[:, 2] * faces[:, 3]))
        return faces[idx]

    def face_nearest(self, faces, cx, cy):
        """Pick the detected face whose centre is closest to (cx, cy)."""
        if faces is None or len(faces) == 0:
            return None
        centres_x = faces[:, 0] + faces[:, 2] / 2.0
        centres_y = faces[:, 1] + faces[:, 3] / 2.0
        dist = np.abs(centres_x - cx) + np.abs(centres_y - cy)
        return faces[int(np.argmin(dist))]

    def embedding(self, bgr, face_row):
        """Aligned-crop a single detected face and return its 128-d embedding."""
        aligned = self.recognizer.alignCrop(bgr, face_row)
        feat = self.recognizer.feature(aligned)
        return feat.flatten().astype(np.float32)

    def embedding_from_image(self, bgr):
        """Detect the largest face in a full image and return its embedding.

        Returns None if no face is found. Used at enrollment time.
        """
        faces = self.detect(bgr)
        face = self.largest_face(faces)
        if face is None:
            return None
        return self.embedding(bgr, face)

    @staticmethod
    def cosine(a, b):
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)


# Module-level singleton, created lazily so import never fails the whole app.
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = FaceEngine()
    return _engine


class Gallery:
    """Holds enrolled embeddings and matches a query embedding to a student."""

    def __init__(self):
        self.embeddings: list[np.ndarray] = []   # one per enrolled photo
        self.labels:     list[int]        = []   # index into names/prns
        self.names:      list[str]        = []
        self.prns:       list[str]        = []

    @property
    def ready(self) -> bool:
        return len(self.embeddings) > 0

    def match(self, query: np.ndarray):
        """Return (name, prn, similarity) for the best match, or (None,None,sim).

        Uses the max similarity PER student, then requires the top student to
        beat the runner-up by MARGIN. This rejects ambiguous matches (a stranger
        or look-alike that scores similarly against two enrolled people).
        """
        if not self.embeddings:
            return None, None, 0.0

        # Best similarity per label (student)
        per_label: dict[int, float] = {}
        for emb, lab in zip(self.embeddings, self.labels):
            s = self.cosine_sim(query, emb)
            if s > per_label.get(lab, -1.0):
                per_label[lab] = s

        ranked = sorted(per_label.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_sim = ranked[0]
        second_sim = ranked[1][1] if len(ranked) > 1 else -1.0

        if top_sim >= COSINE_THRESHOLD and (top_sim - second_sim) >= MARGIN:
            return self.names[top_label], self.prns[top_label], top_sim
        return None, None, top_sim

    @staticmethod
    def cosine_sim(a, b):
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)
