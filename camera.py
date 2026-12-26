# -*- coding: utf-8 -*-
import csv
import cv2
import json
import os
import threading
import time
from collections import Counter, deque
from datetime import datetime
from typing import NamedTuple

try:
    from phone_detection import PhoneDetector
    _PHONE_DETECTOR_AVAILABLE = True
except ImportError as e:
    _PHONE_DETECTOR_AVAILABLE = False
    print(f"[phone] PhoneDetector import failed: {e} – phone detection disabled.")

from face_id import FaceIdentifier, MIN_FACE_WIDTH, match_faces

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python        import BaseOptions
from mediapipe.tasks.python.vision import (FaceLandmarker,
                                            FaceLandmarkerOptions,
                                            RunningMode)

# ---------------------------------------------------------------------------
# Model path & profile directory
# ---------------------------------------------------------------------------
_MODEL_PATH   = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
_PROFILES_DIR = os.path.join(os.path.dirname(__file__), "static", "profiles")

def _load_student_info():
    path = os.path.join(_PROFILES_DIR, "student_info.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def _save_student_info(data):
    path = os.path.join(_PROFILES_DIR, "student_info.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Phone detection constants  (YOLOv8-nano, COCO class 67 = cell phone)
# ---------------------------------------------------------------------------
_PHONE_CONF             = 0.30    # no phone-free test photo scored above 0.03
_OBJECT_INTERVAL        = 0.30    # seconds between YOLO runs (own thread)
_PHONE_WINDOW           = 5       # a phone must show up in 2 of the last 5 runs
_PHONE_GAZE_DOWN_V      = 0.68    # gaze_v above this = looking DOWN at a device
_PHONE_SPATIAL_MARGIN   = 0.30    # horizontal margin (fraction of face-box width)
                                  # for associating a phone box to a face
_PHONE_FOCUS_PENALTY    = 30.0    # extra focus-score penalty per frame, phone-distracted

# Consecutive looks that must agree before a student is marked present, and the
# shortest time between two looks (a full class takes longer than this).
_MARK_AFTER    = 4
_LOOK_INTERVAL = 0.25


def _new_landmarker(num_faces: int, mode=RunningMode.IMAGE):
    return FaceLandmarker.create_from_options(FaceLandmarkerOptions(
        base_options = BaseOptions(model_asset_path=_MODEL_PATH),
        running_mode = mode,
        num_faces    = num_faces,
        min_face_detection_confidence = 0.5,
        min_face_presence_confidence  = 0.5,
        min_tracking_confidence       = 0.4,
        output_face_blendshapes       = True,
        output_facial_transformation_matrixes = False,
    ))


def _parse_profile(fname: str, enrolled: dict) -> tuple[str, str] | None:
    """Split 'name_PRN_index.jpg' (or legacy 'name_PRN.jpg') into (name, PRN)."""
    stem, ext = os.path.splitext(fname)
    if ext.lower() not in {".jpg", ".jpeg", ".png"}:
        return None
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-1].isdigit() and (
            parts[-2].isdigit() or parts[-2] in enrolled):
        return "_".join(parts[:-2]).strip(), parts[-2].strip()
    if len(parts) >= 2:
        return "_".join(parts[:-1]).strip(), parts[-1].strip()
    return None


def profile_photos() -> dict[str, list[str]]:
    """Return the enrollment photo paths of every student, keyed by PRN."""
    enrolled, photos = _load_student_info(), {}
    os.makedirs(_PROFILES_DIR, exist_ok=True)
    for fname in sorted(os.listdir(_PROFILES_DIR)):
        parsed = _parse_profile(fname, enrolled)
        if parsed:
            photos.setdefault(parsed[1], []).append(os.path.join(_PROFILES_DIR, fname))
    return photos


def delete_profile_photos(prn: str) -> int:
    """Delete every enrollment photo belonging to *prn*; return how many."""
    paths = profile_photos().get(prn, [])
    for path in paths:
        os.remove(path)
    return len(paths)


class Gallery(NamedTuple):
    """Enrolled students; row i of *embeddings* belongs to names[i] / prns[i]."""
    names:      list[str]
    prns:       list[str]
    roll_nos:   list[str]
    embeddings: np.ndarray


# (file name, modified time) -> embedding, so enrolling one student does not
# mean re-reading the photos of the whole class.
_photo_cache: dict[tuple[str, float], np.ndarray | None] = {}


def _load_gallery(identifier: FaceIdentifier) -> Gallery:
    enrolled = _load_student_info()
    names:  dict[str, str]  = {}       # PRN -> display name
    photos: dict[str, list] = {}       # PRN -> embeddings

    os.makedirs(_PROFILES_DIR, exist_ok=True)
    for fname in sorted(os.listdir(_PROFILES_DIR)):
        parsed = _parse_profile(fname, enrolled)
        if parsed is None:
            continue
        file_name, prn = parsed

        path = os.path.join(_PROFILES_DIR, fname)
        key  = (fname, os.path.getmtime(path))
        if key not in _photo_cache:
            img  = cv2.imread(path)
            face = identifier.largest_face(img) if img is not None else None
            _photo_cache[key] = identifier.embed(img, face) if face is not None else None
        if _photo_cache[key] is None:
            print(f"[enroll] No usable face in '{fname}' - skipping.")
            continue

        # student_info.json is the source of truth, so edits show up here.
        name = enrolled.get(prn, {}).get("name") or file_name.replace("-", " ")
        names[prn] = name.title() if name.islower() else name
        photos.setdefault(prn, []).append(_photo_cache[key])

    means = [np.mean(photos[prn], axis=0) for prn in names]
    print(f"[enroll] {len(names)} student(s) ready for recognition.")
    return Gallery(
        names      = list(names.values()),
        prns       = list(names),
        roll_nos   = [enrolled.get(prn, {}).get("roll_no", "") for prn in names],
        embeddings = np.array([m / np.linalg.norm(m) for m in means], np.float32).reshape(-1, 128),
    )

# PhoneDetector encapsulates initialization and detection functions,
# replacing the legacy _init_phone_detector and _detect_phones.


def _correlate_phone_face(
    phone_boxes: list[tuple[int, int, int, int]],
    face_box: tuple[int, int, int, int],
    gaze_v: float,
    frame_h: int,
) -> bool:
    """Return True when BOTH spatial AND gaze conditions are met:

    Spatial — a detected phone box must overlap the student's body zone
    (the region directly below their face, extending to the bottom of the
    frame, widened by _PHONE_SPATIAL_MARGIN × face width).

    Gaze    — the student's vertical gaze ratio must exceed
    _PHONE_GAZE_DOWN_V (i.e., they are looking downward, toward their lap
    or desk where a phone would typically be held).

    Requiring both conditions eliminates false positives such as a phone
    lying on a desk that the student is not actively looking at.
    """
    if not phone_boxes:
        return False

    # Gaze gate — must be looking down first
    if gaze_v < _PHONE_GAZE_DOWN_V:
        return False

    fx1, fy1, fx2, fy2 = face_box
    face_w  = max(1, fx2 - fx1)
    margin  = int(face_w * _PHONE_SPATIAL_MARGIN)

    # Body zone: region below the face extended to frame bottom
    bz_x1 = fx1 - margin
    bz_y1 = fy2              # starts right below the chin
    bz_x2 = fx2 + margin
    bz_y2 = frame_h

    for (px1, py1, px2, py2) in phone_boxes:
        # Intersection-over-phone: phone must overlap the body zone
        ix1 = max(bz_x1, px1)
        iy1 = max(bz_y1, py1)
        ix2 = min(bz_x2, px2)
        iy2 = min(bz_y2, py2)
        if ix2 > ix1 and iy2 > iy1:
            return True   # spatial + gaze both confirmed

    return False


# ---------------------------------------------------------------------------
# Landmark index groups
# ---------------------------------------------------------------------------
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

POSE_INDICES = [
    1,    # Nose tip
    152,  # Chin
    263,  # Left eye corner
    33,   # Right eye corner
    287,  # Left mouth corner
    57,   # Right mouth corner
]

MODEL_3D = np.array([
    [ 0.0,    0.0,    0.0],
    [ 0.0,  -63.6,  -12.5],
    [-43.3,  32.7,  -26.0],
    [ 43.3,  32.7,  -26.0],
    [-28.9, -28.9,  -24.1],
    [ 28.9, -28.9,  -24.1],
], dtype=np.float64)

LEFT_IRIS   = 468
RIGHT_IRIS  = 473

LEFT_EYE_INNER  = 362;  LEFT_EYE_OUTER  = 263
LEFT_EYE_TOP    = 386;  LEFT_EYE_BOTTOM = 374
RIGHT_EYE_INNER = 133;  RIGHT_EYE_OUTER = 33
RIGHT_EYE_TOP   = 159;  RIGHT_EYE_BOTTOM= 145

# ---------------------------------------------------------------------------
# Detection thresholds
# ---------------------------------------------------------------------------
EAR_THRESHOLD   = 0.21
YAW_THRESHOLD   = 25.0
PITCH_THRESHOLD = 20.0

GAZE_H_LOW  = 0.38
GAZE_H_HIGH = 0.62
GAZE_V_LOW  = 0.30
GAZE_V_HIGH = 0.75

# Focus score penalty weights
GAZE_AWAY_PENALTY = 28.0
HEAD_YAW_SCALE    = 0.6
HEAD_PITCH_SCALE  = 0.4
EAR_PEN_PER_FRAME = 2.0


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def compute_ear(lms: np.ndarray, idx: list) -> float:
    p = lms[idx]
    A = _dist(p[1], p[5])
    B = _dist(p[2], p[4])
    C = _dist(p[0], p[3])
    return float((A + B) / (2.0 * C + 1e-9))


def compute_head_pose(pts2d: np.ndarray, fw: int, fh: int) -> dict:
    focal = float(fw)
    cam   = np.array([[focal, 0, fw / 2.0],
                      [0, focal, fh / 2.0],
                      [0,     0,      1.0]], dtype=np.float64)
    dist  = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(MODEL_3D, pts2d, cam, dist,
                                   flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

    rmat, _ = cv2.Rodrigues(rvec)
    proj    = cv2.hconcat([rmat, tvec])
    _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
    euler   = euler.flatten()
    return {"yaw": float(euler[1]), "pitch": float(euler[0]), "roll": float(euler[2])}


def compute_gaze(lms: np.ndarray) -> dict:
    if len(lms) < 478:
        return {"direction": "N/A", "h_ratio": 0.5, "v_ratio": 0.5}

    def _ratio(iris_idx, inner, outer, top, bot):
        ix, iy = lms[iris_idx]
        x_min  = min(lms[inner, 0], lms[outer, 0])
        x_max  = max(lms[inner, 0], lms[outer, 0])
        y_top  = lms[top, 1]
        y_bot  = lms[bot, 1]
        h = (ix - x_min) / (x_max - x_min + 1e-9)
        v = (iy - y_top) / (abs(y_bot - y_top) + 1e-9)
        return h, v

    lh, lv = _ratio(LEFT_IRIS,  LEFT_EYE_INNER,  LEFT_EYE_OUTER,  LEFT_EYE_TOP,  LEFT_EYE_BOTTOM)
    rh, rv = _ratio(RIGHT_IRIS, RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM)

    avg_h = (lh + rh) / 2.0
    avg_v = (lv + rv) / 2.0

    if   avg_h < GAZE_H_LOW:  direction = "Left"
    elif avg_h > GAZE_H_HIGH: direction = "Right"
    elif avg_v < GAZE_V_LOW:  direction = "Up"
    elif avg_v > GAZE_V_HIGH: direction = "Down"
    else:                      direction = "Center"

    return {
        "direction": direction,
        "h_ratio":   round(float(avg_h), 3),
        "v_ratio":   round(float(avg_v), 3),
    }


# ---------------------------------------------------------------------------
# Emotion Detection
# ---------------------------------------------------------------------------
_BS_IDX: dict[str, int] = {}

def _bidx(bs: list) -> None:
    global _BS_IDX
    if not _BS_IDX:
        _BS_IDX = {b.category_name: i for i, b in enumerate(bs)}

def _b(bs: list, name: str) -> float:
    i = _BS_IDX.get(name)
    return float(bs[i].score) if i is not None else 0.0

# Weakest expression score that counts; anything below reads as "Neutral".
_EXPRESSION_MIN = 0.30


def detect_emotion(bs: list, history: deque, ear: float = 0.30, roll: float = 0.0) -> str:
    """Return the dominant expression, smoothed over this face's *history*."""
    if not bs:
        return "Neutral"
    _bidx(bs)

    sl = _b(bs, "mouthSmileLeft");  sr  = _b(bs, "mouthSmileRight")
    ql = _b(bs, "cheekSquintLeft"); qr  = _b(bs, "cheekSquintRight")
    fl = _b(bs, "mouthFrownLeft");  fr  = _b(bs, "mouthFrownRight")
    bu = _b(bs, "browInnerUp");     md  = _b(bs, "mouthLowerDownLeft")
    dl = _b(bs, "browDownLeft");    dr  = _b(bs, "browDownRight")
    nl = _b(bs, "noseSneerLeft");   nr  = _b(bs, "noseSneerRight")
    jo = _b(bs, "jawOpen")
    wl = _b(bs, "eyeWideLeft");     wr  = _b(bs, "eyeWideRight")
    ul = _b(bs, "mouthUpperUpLeft");ur  = _b(bs, "mouthUpperUpRight")
    bl = _b(bs, "eyeBlinkLeft");    br_ = _b(bs, "eyeBlinkRight")

    happy     = sl*0.38 + sr*0.38 + ql*0.12 + qr*0.12
    sad       = fl*0.38 + fr*0.38 + bu*0.14 + md*0.10
    angry     = dl*0.38 + dr*0.38 + nl*0.12 + nr*0.12
    surprised = jo*0.35 + wl*0.22 + wr*0.22 + bu*0.21
    disgusted = nl*0.32 + nr*0.32 + ul*0.18 + ur*0.18

    ear_sig = max(0.0, min(1.0, (0.25 - ear) / 0.15))
    sleepy  = bl*0.30 + br_*0.30 + ear_sig*0.40

    brow_asym  = abs(dl - dr)
    brow_mixed = bu * min(dl, dr)
    head_tilt  = min(1.0, abs(roll) / 20.0)
    confused   = brow_asym*0.40 + brow_mixed*0.25 + jo*0.10 + head_tilt*0.25

    scores = {
        "Happy":     happy,
        "Sad":       sad,
        "Angry":     angry,
        "Surprised": surprised,
        "Disgusted": disgusted,
        "Sleepy":    sleepy,
        "Confused":  confused,
    }
    best, bscore = max(scores.items(), key=lambda x: x[1])
    history.append(best if bscore >= _EXPRESSION_MIN else "Neutral")
    return Counter(history).most_common(1)[0][0]


# ---------------------------------------------------------------------------
# Boredom Tracker
# ---------------------------------------------------------------------------
class BoredomTracker:
    _KEYS = [
        "mouthSmileLeft", "mouthSmileRight",
        "mouthFrownLeft", "mouthFrownRight",
        "browInnerUp",
        "browDownLeft",   "browDownRight",
        "jawOpen",
        "eyeWideLeft",    "eyeWideRight",
    ]

    def __init__(self, window_sec: int = 60, sample_hz: float = 2.0,
                 var_thr: float = 0.0015, expr_thr: float = 0.12):
        self._buf      = deque(maxlen=int(window_sec * sample_hz))
        self._interval = 1.0 / sample_hz
        self._last_t   = 0.0
        self.var_thr   = var_thr
        self.expr_thr  = expr_thr

    def _expr(self, bs: list) -> float:
        return sum(_b(bs, k) for k in self._KEYS) / len(self._KEYS)

    def update(self, bs: list) -> float:
        now = time.time()
        if bs and (now - self._last_t) >= self._interval:
            self._buf.append(self._expr(bs))
            self._last_t = now

        if len(self._buf) < 10:
            return 0.0

        arr  = np.array(self._buf)
        var  = float(np.var(arr))
        mean = float(np.mean(arr))

        var_s  = max(0.0, min(1.0, (self.var_thr  - var)  / (self.var_thr  + 1e-9)))
        expr_s = max(0.0, min(1.0, (self.expr_thr - mean) / (self.expr_thr + 1e-9)))
        return round(var_s * expr_s, 3)

    @property
    def ready(self) -> bool:
        return len(self._buf) >= 10


# ---------------------------------------------------------------------------
# Database path (shared with app.py — both use the same file)
# ---------------------------------------------------------------------------
_DB_PATH  = os.path.join(os.path.dirname(__file__), "classroom.db")
_LOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
_DB_LOCK  = threading.Lock()   # serialises background-thread writes


def _db_conn():
    """Open a short-lived sqlite3 connection with WAL mode enabled.

    WAL (Write-Ahead Logging) lets Flask routes read the DB while the
    background capture thread is writing without blocking each other.
    """
    conn = __import__("sqlite3").connect(_DB_PATH, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ---------------------------------------------------------------------------
# Session summary (shared by the live report and past sessions)
# ---------------------------------------------------------------------------
def summarize_metrics(rows: list[dict]) -> dict:
    """Summarise metric snapshots into the focus / emotion / phone report."""
    seen = [r for r in rows if r["face_count"] > 0]   # focus needs a visible face
    n    = len(seen)

    def pct(count: int, total: int) -> float:
        return round(count / total * 100, 1) if total else 0.0

    drowsy, run = 0, 0
    for r in seen:
        run = run + 1 if r["ear"] < EAR_THRESHOLD else 0
        if run == 3:
            drowsy += 1

    phones = [r["phone_alerts"] or 0 for r in rows]
    fs     = [r["focus_score"] for r in seen]
    bored  = [r["boredom"]     for r in seen]
    status = Counter(r["status"]  for r in seen)
    emo    = Counter(r["emotion"] for r in seen)

    return {
        "total_records": len(rows),
        "focus": {
            "mean":           round(sum(fs) / n, 2) if n else None,
            "max":            round(max(fs), 2)     if n else None,
            "min":            round(min(fs), 2)     if n else None,
            "std":            round(float(np.std(fs)), 2) if n else None,
            "pct_focused":    pct(status["Focused"], n),
            "pct_distracted": pct(status["Distracted"], n),
        },
        "drowsiness_alerts": drowsy,
        "phone": {
            # Consecutive snapshots with a phone count as one alert.
            "alerts":       sum(1 for prev, cur in zip([0] + phones, phones) if cur and not prev),
            "pct_time":     pct(sum(1 for p in phones if p), len(phones)),
            "max_at_once":  max(phones, default=0),
        },
        "emotion": {
            "peak":         emo.most_common(1)[0][0] if emo else "N/A",
            "distribution": {k: pct(v, n) for k, v in emo.items()},
        },
        "boredom": {
            "mean": round(sum(bored) / n, 3) if n else 0.0,
            "max":  round(max(bored), 3)     if n else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# Data Logger
# ---------------------------------------------------------------------------
class DataLogger:
    """Logs classroom metrics and attendance to SQLite + keeps an in-memory
    rolling buffer for the live focus chart.

    Parameters
    ----------
    session_log_id : int | None
        The active SessionLog PK.  Attendance and metrics are recorded (in
        memory and in the DB) only while this is set.  After a session ends its
        data stays in memory, so the report and exports still work, until the
        next session starts.
    """

    FIELDS = ["timestamp", "ear", "yaw", "pitch", "roll",
              "focus_score", "status", "emotion", "boredom",
              "face_count", "phone_alerts"]

    def __init__(self, session_log_id: int | None = None):
        self.records: list[dict] = []
        # Attendance roster: keyed by PRN so duplicate marks are silently ignored.
        self._attendance: dict[str, dict] = {}
        # Students the teacher removed: the camera must not mark them again.
        self._removed: set[str] = set()
        self._session_log_id: int | None  = session_log_id
        self._report_session_id: int | None = session_log_id
        self._started_at: datetime | None = None
        self._ended_at:   datetime | None = None
        # The capture thread writes while Flask threads bind / read / clear.
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Session binding
    # ------------------------------------------------------------------
    def bind_session(self, session_log_id: int) -> None:
        """Start recording into a SessionLog row, dropping any older data."""
        with self._lock:
            self.clear()
            self._session_log_id = self._report_session_id = session_log_id
            self._started_at = datetime.now()
        print(f"[db] DataLogger bound to session_log_id={session_log_id}")

    def unbind_session(self) -> None:
        """Stop recording; the finished session stays available for reports."""
        with self._lock:
            self._session_log_id = None
            self._ended_at = datetime.now()
        print("[db] DataLogger unbound from session.")

    # ------------------------------------------------------------------
    # Attendance
    # ------------------------------------------------------------------
    def mark_present(self, name: str, prn: str, roll_no: str = "",
                     by_teacher: bool = False) -> bool:
        """Mark a student present in the active session (memory + SQLite).

        Returns False when no session is running. A student the teacher removed
        can only be marked again by the teacher.
        """
        with self._lock:
            if self._session_log_id is None:
                return False
            if by_teacher:
                self._removed.discard(prn)
            if prn in self._attendance or prn in self._removed:
                return True

            marked_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._attendance[prn] = {"name": name, "prn": prn,
                                     "roll_no": roll_no, "marked_at": marked_at}

            with _DB_LOCK:
                try:
                    conn = _db_conn()
                    conn.execute(
                        """INSERT INTO attendance_records
                           (session_log_id, student_name, student_prn,
                            student_roll_no, marked_at)
                           VALUES (?, ?, ?, ?, ?)""",
                        (self._session_log_id, name, prn, roll_no, marked_at),
                    )
                    conn.commit()
                    conn.close()
                    print(f"[db] Attendance saved: {name} (PRN {prn})")
                except Exception as exc:
                    print(f"[db] Attendance write error: {exc}")
            return True

    def remove_attendance(self, prn: str) -> bool:
        """Undo a present mark. Returns False when no session is running."""
        with self._lock:
            if self._session_log_id is None:
                return False
            with _DB_LOCK:
                conn = _db_conn()
                try:
                    conn.execute("DELETE FROM attendance_records "
                                 "WHERE session_log_id = ? AND student_prn = ?",
                                 (self._session_log_id, prn))
                    conn.commit()
                finally:
                    conn.close()
            self._attendance.pop(prn, None)
            self._removed.add(prn)
            return True

    @property
    def has_session(self) -> bool:
        """True while a session runs, and after it ends until the next one."""
        return self._report_session_id is not None

    @property
    def attendance_roster(self) -> list[dict]:
        """Return the current in-memory attendance list sorted by name."""
        with self._lock:
            return sorted(self._attendance.values(), key=lambda r: r["name"])

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def log(self, ear, yaw, pitch, roll, gaze,
            focus_score, status, emotion, boredom,
            face_count: int = 0, phone_alerts: int = 0) -> None:
        """Append a classroom-aggregate snapshot to the active session."""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        record = {
            "timestamp"  : ts,
            "ear"        : round(ear,         4),
            "yaw"        : round(yaw,         2),
            "pitch"      : round(pitch,        2),
            "roll"       : round(roll,         2),
            "gaze"       : gaze,
            "focus_score": round(focus_score,  2),
            "status"     : status,
            "emotion"    : emotion,
            "boredom"    : round(boredom,      3),
            "face_count" : face_count,
            "phone_alerts": phone_alerts,
        }
        with self._lock:
            if self._session_log_id is None:
                return
            self.records.append(record)

            with _DB_LOCK:
                try:
                    conn = _db_conn()
                    conn.execute(
                        """INSERT INTO metrics_logs
                           (session_log_id, timestamp, ear, yaw, pitch, roll,
                            focus_score, status, emotion, boredom, face_count,
                            phone_alerts)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (self._session_log_id, ts,
                         record["ear"], record["yaw"], record["pitch"],
                         record["roll"], record["focus_score"],
                         record["status"], record["emotion"],
                         record["boredom"], face_count, phone_alerts),
                    )
                    conn.commit()
                    conn.close()
                except Exception as exc:
                    print(f"[db] Metrics write error: {exc}")

    # ------------------------------------------------------------------
    # Export / Report  (read from in-memory records for speed)
    # ------------------------------------------------------------------
    def export_csv(self, path: str | None = None) -> str:
        if path is None:
            os.makedirs(_LOGS_DIR, exist_ok=True)
            path = os.path.join(_LOGS_DIR, f"session_{datetime.now():%Y%m%d_%H%M%S}.csv")
        import csv as _csv
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows({k: v for k, v in r.items() if k in self.FIELDS}
                        for r in list(self.records))
        return path

    def generate_report(self) -> dict:
        with self._lock:
            records    = list(self.records)
            attendance = self.attendance_roster
            session_id = self._report_session_id
            started    = self._started_at
            ended      = self._ended_at or datetime.now()
        if session_id is None:
            return {"error": "No data recorded yet. Start a session first."}

        measured = (summarize_metrics(records) if records
                    else {"error": "No engagement data was recorded for this session."})
        return {
            "generated_at"         : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "session_log_id"       : session_id,
            "session_duration_sec" : round((ended - started).total_seconds()) if started else 0,
            **measured,
            "attendance": {
                "total_present": len(attendance),
                "students":      attendance,
            },
        }

    def export_report_json(self, path: str | None = None) -> str:
        if path is None:
            os.makedirs(_LOGS_DIR, exist_ok=True)
            path = os.path.join(_LOGS_DIR, f"report_{datetime.now():%Y%m%d_%H%M%S}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.generate_report(), f, indent=2)
        return path

    def clear(self) -> None:
        """Reset in-memory state.  DB rows are permanent and untouched."""
        with self._lock:
            self.records = []
            self._attendance = {}
            self._removed = set()
            self._session_log_id = self._report_session_id = None
            self._started_at = self._ended_at = None


# ===========================================================================
# VIDEO CAMERA  --  Main Vision Engine
# ===========================================================================

def list_available_cameras(max_test: int = 5) -> list[int]:
    """Scan camera indices 0..max_test-1 and return those that open."""
    available = []
    for idx in range(max_test):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                available.append(idx)
        cap.release()
    return available


class VideoCamera:

    # Capture resolution fed to OpenCV (must match what the USB cam supports well)
    _CAP_W = 1280
    _CAP_H = 720

    # Inference downscale target – MediaPipe sees this smaller frame only
    _INFER_W = 640
    _INFER_H = 480

    def __init__(self, camera_index: int = 1):
        """Open the external USB webcam at *camera_index* (default: 1).

        Capture at 1920×1080 for crisp visuals; MediaPipe inference runs on
        a 1280×720 downscaled copy for performance.
        """
        print(f"[camera] Trying to open camera index {camera_index} ...")

        # 1st attempt: DirectShow backend (best for Windows / USB webcams)
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            print(f"[camera] CAP_DSHOW failed, falling back to default backend ...")
            self.cap = cv2.VideoCapture(camera_index)

        # 2nd attempt: auto-scan if the requested index still does not work
        if not self.cap.isOpened():
            print(f"[camera] Index {camera_index} not available. Scanning for any webcam ...")
            available = list_available_cameras()
            if available:
                fallback = available[0]
                print(f"[camera] Found cameras at indices: {available}. Using index {fallback}.")
                self.cap = cv2.VideoCapture(fallback, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(fallback)
            else:
                raise RuntimeError(
                    "[camera] No webcam detected. "
                    "Please connect your webcam and restart the application."
                )

        # ── Stable 720p capture for the external USB webcam ──────────────
        # 1080p caused a hard 1 FPS bottleneck on this hardware;
        # 1280×720 is widely supported and keeps the feed smooth.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self._CAP_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._CAP_H)
        self.cap.set(cv2.CAP_PROP_FPS,          30)
        # Keep the OS-level capture buffer at 1 frame so cap.read() always
        # returns the *latest* frame instead of one that is several frames old.
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Warm-up: flush initial dark/blank frames
        opened = False
        for _ in range(30):
            ok, _ = self.cap.read()
            if ok:
                opened = True
                break

        if not opened:
            self.cap.release()
            raise RuntimeError(
                "[camera] Webcam opened but could not read a frame. "
                "Check that no other application is using the camera."
            )

        actual_w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"[camera] Webcam ready: {actual_w}x{actual_h} @ {actual_fps:.1f} fps")
        print(f"[camera] Inference downscale target: {self._INFER_W}x{self._INFER_H}")

        # ── Face recognition: everyone in view, in its own thread ────────
        self.identifier = FaceIdentifier()
        self._gallery   = _load_gallery(self.identifier)
        # Faces from the latest look: [{"box", "name", "prn", "score"}, ...].
        # Replaced as a whole by _identity_loop.
        self._identified: list[dict] = []
        self._streaks: dict[str, int] = {}     # PRN -> consecutive looks matched

        # ── Object detector (YOLOv8-nano): phones and people ────────────
        # Runs in its own thread, because full-resolution YOLO is too slow
        # for the video loop.
        self._phone_detector: PhoneDetector | None = None
        if _PHONE_DETECTOR_AVAILABLE:
            try:
                self._phone_detector = PhoneDetector(model_path="yolov8n.pt", conf_threshold=_PHONE_CONF)
            except Exception as e:
                print(f"[phone] Failed to load PhoneDetector: {e}")

        # (confirmed phones, people visible) - replaced as a whole by _object_loop
        self._objects: tuple[list[dict], int] = ([], 0)
        self._phone_peak: int = 0        # most alerts since the last logged snapshot

        # ── MediaPipe: allow up to 10 simultaneous faces (classroom mode) ──
        # VIDEO mode follows a face from frame to frame, so it is not lost as
        # easily when a student tilts their head down.
        self.landmarker = _new_landmarker(num_faces=10, mode=RunningMode.VIDEO)
        self._video_t0  = time.monotonic()
        self._video_ts  = -1

        self.logger   = DataLogger()
        self._prev_t  = time.time()
        self._log_ctr = 0
        self._LOG_EVERY = 15

        # ── Per-face state dicts (keyed by face index 0..N-1) ──
        # Each entry holds an independent boredom tracker, EAR counter,
        # and focus-score history.
        self._face_state: dict[int, dict] = {}

        # ── Producer / consumer decoupling ────────────────────────────────
        # A background daemon thread runs the full capture+inference pipeline
        # and stores the finished JPEG in _latest_jpg.  The Flask /video_feed
        # route reads _latest_jpg under a lock – never blocking on ML work.
        self._latest_jpg: bytes | None = None
        self._latest_clean_frame = None
        self._frame_lock  = threading.Lock()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="CaptureThread")
        self._capture_thread.start()
        threading.Thread(target=self._identity_loop, daemon=True, name="IdentityThread").start()
        if self._phone_detector is not None:
            threading.Thread(target=self._object_loop, daemon=True, name="ObjectThread").start()
        print("[camera] Background capture thread started.")

        # ── Class-level (aggregated) metrics exposed to the API ──
        self.metrics: dict = {
            # Classroom aggregates
            "face_count":    0,        # faces close enough to measure focus
            "people_in_view": 0,       # every face found, near or far
            "status":        "No Face",
            "focus_score":   0.0,
            "ear":           0.0,
            "yaw":           0.0,
            "pitch":         0.0,
            "roll":          0.0,
            "gaze":          "N/A",
            "gaze_h":        0.5,
            "gaze_v":        0.5,
            "gaze_state":    "N/A",
            "boredom":       0.0,
            "emotion":       "N/A",
            "fps":           0.0,
            "phone_alerts":  0,    # how many students are phone-distracted
            "face_data":     [],
        }

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------
    def _lm_arr(self, lms, w, h) -> np.ndarray:
        return np.array([[l.x*w, l.y*h] for l in lms], dtype=np.float64)

    def _get_face_state(self, face_id: int) -> dict:
        """Return (creating if needed) the per-face mutable state dict."""
        if face_id not in self._face_state:
            self._face_state[face_id] = {
                "boredom":   BoredomTracker(),
                "ear_ctr":   0,
                "focus_hist": deque(maxlen=30),
                "emotions":  deque(maxlen=8),
            }
        return self._face_state[face_id]

    def _identity_loop(self) -> None:
        """Keep identifying everyone in the newest frame and mark attendance."""
        last_frame = None
        while True:
            started = time.monotonic()
            with self._frame_lock:
                frame = self._latest_clean_frame
            if frame is not None and frame is not last_frame:
                try:
                    self._identify_everyone(frame)
                except Exception as exc:
                    print(f"[recognize] error: {exc}")
                last_frame = frame
            time.sleep(max(0.02, _LOOK_INTERVAL - (time.monotonic() - started)))

    def _identify_everyone(self, frame: np.ndarray) -> None:
        gallery = self._gallery
        faces   = self.identifier.detect(frame)
        usable  = [f for f in faces if f[2] >= MIN_FACE_WIDTH]
        vectors = np.array([self.identifier.embed(frame, f) for f in usable],
                           np.float32).reshape(-1, 128)
        matches = match_faces(vectors, gallery.embeddings)

        found, streaks = [], {}
        for face, (idx, score) in zip(usable, matches):
            x, y, w, h = (int(v) for v in face[:4])
            known = idx is not None
            found.append({"box":   (x, y, x + w, y + h),
                          "name":  gallery.names[idx] if known else "Unknown",
                          "prn":   gallery.prns[idx]  if known else "—",
                          "score": round(score, 2)})
            if known:
                # Students missing from a look drop out of the dict, which
                # resets their streak: scattered matches never add up.
                prn = gallery.prns[idx]
                streaks[prn] = self._streaks.get(prn, 0) + 1
                if streaks[prn] >= _MARK_AFTER:
                    self.logger.mark_present(gallery.names[idx], prn, gallery.roll_nos[idx])
        for face in faces:
            if face[2] < MIN_FACE_WIDTH:
                x, y, w, h = (int(v) for v in face[:4])
                found.append({"box": (x, y, x + w, y + h), "name": "Unknown", "prn": "—", "score": 0.0})

        before = {f["prn"] for f in self._identified}
        if {f["prn"] for f in found} != before:
            print("[recognize] in view: " +
                  (", ".join(f"{f['name']} ({f['score']:.2f})" for f in found) or "nobody"))
        self._streaks    = streaks
        self._identified = found

    @staticmethod
    def _who_is_at(face_box, candidates: list[dict]) -> dict | None:
        """Take the identified face at *face_box* out of *candidates*."""
        cx, cy = (face_box[0] + face_box[2]) / 2, (face_box[1] + face_box[3]) / 2
        def distance(c):
            x1, y1, x2, y2 = c["box"]
            return np.hypot((x1 + x2) / 2 - cx, (y1 + y2) / 2 - cy) / max(1, x2 - x1)
        best = min(candidates, key=distance, default=None)
        if best is None or distance(best) > 0.6:
            return None
        candidates.remove(best)
        return best

    def _focus_score(self, face_id: int,
                     ear: float, yaw: float, pitch: float,
                     is_distracted: bool,
                     phone_distracted: bool = False) -> tuple[float, str]:
        """Compute a smoothed focus score for a specific face.

        When *phone_distracted* is True an extra penalty is applied on top of
        the normal distraction penalties, dragging the class average down on
        the teacher’s dashboard chart.
        """
        state = self._get_face_state(face_id)
        score = 100.0

        if ear < EAR_THRESHOLD:
            state["ear_ctr"] += 1
            score -= min(40.0, state["ear_ctr"] * EAR_PEN_PER_FRAME)
        else:
            state["ear_ctr"] = max(0, state["ear_ctr"] - 2)

        score -= min(20.0, max(0.0, abs(yaw)   - YAW_THRESHOLD)   * HEAD_YAW_SCALE)
        score -= min(10.0, max(0.0, abs(pitch)  - PITCH_THRESHOLD) * HEAD_PITCH_SCALE)

        if is_distracted:
            score -= GAZE_AWAY_PENALTY

        # Phone-distraction penalty stacks on top of gaze distraction
        if phone_distracted:
            score -= _PHONE_FOCUS_PENALTY

        score = max(0.0, min(100.0, score))
        state["focus_hist"].append(score)
        smoothed = float(np.mean(state["focus_hist"]))
        return round(smoothed, 1), "Focused" if smoothed >= 60 else "Distracted"

    @staticmethod
    def _draw_person(frame: np.ndarray, box, name: str, phone: bool = False) -> None:
        """Draw a thin box and a name tag: green = recognised, grey = unknown,
        red = using a phone."""
        x1, y1, x2, y2 = (int(v) for v in box)
        colour = (60, 50, 200) if phone else (110, 110, 110) if name == "Unknown" else (84, 111, 31)
        label  = f"{name} - phone" if phone else name
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.45
        (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        top = max(0, y1 - th - 10)
        cv2.rectangle(frame, (x1 - 1, top), (x1 + tw + 10, top + th + 10), colour, -1)
        cv2.putText(frame, label, (x1 + 5, top + th + 4), font, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # -----------------------------------------------------------------------
    # Background capture loop  (runs in its own daemon thread)
    # -----------------------------------------------------------------------
    def _capture_loop(self) -> None:
        """Continuously capture and process frames in the background.

        Results are stored in *_latest_jpg* under *_frame_lock*.  The Flask
        streaming thread reads from that cache without ever blocking on ML.
        """
        while True:
            try:
                jpg = self._process_frame()
                if jpg is not None:
                    with self._frame_lock:
                        self._latest_jpg = jpg
            except Exception as exc:
                print(f"[camera] capture loop error: {exc}")

    def _object_loop(self) -> None:
        """Keep looking for phones and people in the newest clean frame."""
        recent: deque = deque(maxlen=_PHONE_WINDOW)
        while True:
            time.sleep(_OBJECT_INTERVAL)
            with self._frame_lock:
                frame = self._latest_clean_frame
            if frame is None:
                continue
            try:
                phones, people = self._phone_detector.detect(frame)
            except Exception as exc:
                print(f"[phone] detection error: {exc}")
                continue
            recent.append(phones)
            hits = [p for p in recent if p]
            self._objects = (hits[-1] if len(hits) >= 2 else [], people)

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------
    def get_frame(self) -> bytes | None:
        """Return the most recently processed JPEG frame.

        This is deliberately non-blocking: it just reads the cached bytes that
        the background capture thread deposited.  If no frame is ready yet
        (first ~100 ms of startup) it returns None and the caller skips.
        """
        with self._frame_lock:
            return self._latest_jpg

    def _process_frame(self) -> bytes | None:
        ok, frame = self.cap.read()
        if not ok:
            return None

        # Mirror so the feed feels natural (external cameras are not mirrored)
        frame  = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]          # high-res dimensions (e.g. 1920×1080)
        
        with self._frame_lock:
            self._latest_clean_frame = frame.copy()

        now = time.time()
        fps = 1.0 / max(now - self._prev_t, 1e-9)
        self._prev_t = now

        # ── ① Downscale for inference ─────────────────────────────────────
        # Keep the original full-res `frame` for drawing; run MediaPipe on a
        # lighter copy so landmark detection stays performant.
        infer_w, infer_h = self._INFER_W, self._INFER_H
        # Respect actual capture resolution (camera may not support 1080p)
        if fw > infer_w or fh > infer_h:
            small = cv2.resize(frame, (infer_w, infer_h),
                               interpolation=cv2.INTER_LINEAR)
        else:
            small = frame          # already small enough – no copy needed
            infer_w, infer_h = fw, fh

        # Scale factors: convert inference coords → full-res render coords
        scale_x = fw / infer_w
        scale_y = fh / infer_h

        # ── ② Run MediaPipe on the downscaled frame ───────────────────────
        rgb    = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._video_ts = max(self._video_ts + 1,      # must strictly increase
                             int((time.monotonic() - self._video_t0) * 1000))
        result = self.landmarker.detect_for_video(mp_img, self._video_ts)

        # ── ②b Phones / people found by the object thread ─────────────────
        phones, people = self._objects
        phone_boxes = [d["box"] for d in phones]
        if phones:
            self._phone_detector.draw_warnings(frame, phones)

        # ── ③ Per-face inference loop ─────────────────────────────────────
        face_data: list[dict] = []
        in_view    = list(self._identified)     # everyone found by the identity thread
        unmeasured = list(in_view)              # those MediaPipe is too short-sighted for

        if result.face_landmarks:
            for face_id, face_lms in enumerate(result.face_landmarks):
                # Map landmarks to inference-frame pixel coordinates
                lms  = self._lm_arr(face_lms, infer_w, infer_h)

                # --- EAR (Eye-Aspect-Ratio) ---
                ear = (compute_ear(lms, LEFT_EYE) +
                       compute_ear(lms, RIGHT_EYE)) / 2.0

                # --- Head Pose (runs on inference-frame dims) ---
                pose = compute_head_pose(
                    lms[POSE_INDICES].astype(np.float64), infer_w, infer_h)

                # --- Gaze ---
                gaze = compute_gaze(lms)

                # --- Distraction decision ---
                yaw_distracted   = abs(pose["yaw"])   > YAW_THRESHOLD
                pitch_distracted = abs(pose["pitch"])  > PITCH_THRESHOLD
                iris_distracted  = gaze["direction"] != "Center"
                is_distracted    = yaw_distracted or pitch_distracted or iris_distracted
                gaze_state       = "Distracted" if is_distracted else "Centered"

                # --- Blendshapes & Emotion ---
                bs = (result.face_blendshapes[face_id]
                      if result.face_blendshapes else [])
                face_state = self._get_face_state(face_id)
                boredom    = face_state["boredom"].update(bs)
                emotion    = ("Bored"
                              if boredom > 0.5 and face_state["boredom"].ready
                              else detect_emotion(bs, face_state["emotions"], ear=ear, roll=pose["roll"]))

                # ── ③a Phone + gaze spatial correlation ──────────────────
                # Build full-res face bbox for spatial test
                xs_fr = (lms[:, 0] * scale_x).astype(int)
                ys_fr = (lms[:, 1] * scale_y).astype(int)
                face_box_fr = (xs_fr.min(), ys_fr.min(),
                               xs_fr.max(), ys_fr.max())
                # ── ③b Who is this? ──────────────────────────────────────
                who = self._who_is_at(face_box_fr, unmeasured)

                phone_distracted = _correlate_phone_face(
                    phone_boxes, face_box_fr,
                    gaze["v_ratio"], fh)

                # --- Focus Score (single call, phone penalty included) ---
                focus_score, status = self._focus_score(
                    face_id, ear, pose["yaw"], pose["pitch"],
                    is_distracted, phone_distracted=phone_distracted)

                face_info = {
                    "face_id":          face_id,
                    "name":             who["name"]  if who else "Unknown",
                    "prn":              who["prn"]   if who else "—",
                    "confidence":       who["score"] if who else None,
                    "ear":              round(ear, 4),
                    "yaw":              round(pose["yaw"],   2),
                    "pitch":            round(pose["pitch"],  2),
                    "roll":             round(pose["roll"],   2),
                    "gaze":             gaze["direction"],
                    "gaze_h":           gaze["h_ratio"],
                    "gaze_v":           gaze["v_ratio"],
                    "gaze_state":       gaze_state,
                    "focus_score":      focus_score,
                    "status":           status,
                    "emotion":          emotion,
                    "boredom":          boredom,
                    "phone_distracted": phone_distracted,
                }
                face_data.append(face_info)

                self._draw_person(frame, who["box"] if who else face_box_fr,
                                  face_info["name"], phone_distracted)

            # ── ④ Aggregate classroom-level metrics ───────────────────────
            n = len(face_data)

            avg_ear     = round(sum(f["ear"]         for f in face_data) / n, 4)
            avg_yaw     = round(sum(f["yaw"]         for f in face_data) / n, 2)
            avg_pitch   = round(sum(f["pitch"]       for f in face_data) / n, 2)
            avg_roll    = round(sum(f["roll"]        for f in face_data) / n, 2)
            avg_focus   = round(sum(f["focus_score"] for f in face_data) / n, 1)
            avg_boredom = round(sum(f["boredom"]     for f in face_data) / n, 3)
            avg_gaze_h  = round(sum(f["gaze_h"]      for f in face_data) / n, 3)
            avg_gaze_v  = round(sum(f["gaze_v"]      for f in face_data) / n, 3)

            # Majority-vote on gaze direction and status
            gaze_vote    = Counter(f["gaze"]    for f in face_data).most_common(1)[0][0]
            status_vote  = Counter(f["status"]  for f in face_data).most_common(1)[0][0]
            emotion_vote = Counter(f["emotion"] for f in face_data).most_common(1)[0][0]
            gaze_state_v = Counter(f["gaze_state"] for f in face_data).most_common(1)[0][0]
            # Any visible phone counts, even if its user's face is hidden.
            phone_alerts = len(phones)
            self._phone_peak = max(self._phone_peak, phone_alerts)

            self.metrics.update({
                "face_count":   n,
                "people_in_view": max(n, len(in_view)),
                "status":       status_vote,
                "emotion":      emotion_vote,
                "focus_score":  avg_focus,
                "ear":          avg_ear,
                "yaw":          avg_yaw,
                "pitch":        avg_pitch,
                "roll":         avg_roll,
                "gaze":         gaze_vote,
                "gaze_h":       avg_gaze_h,
                "gaze_v":       avg_gaze_v,
                "gaze_state":   gaze_state_v,
                "boredom":      avg_boredom,
                "fps":          round(fps, 1),
                "phone_alerts": phone_alerts,
                "face_data":    face_data,
            })

            # ── ⑤ Log classroom averages every N frames ───────────────────
            self._log_ctr += 1
            if self._log_ctr >= self._LOG_EVERY:
                self.logger.log(
                    avg_ear, avg_yaw, avg_pitch, avg_roll,
                    gaze_vote, avg_focus, status_vote,
                    emotion_vote, avg_boredom, face_count=n,
                    phone_alerts=self._phone_peak)
                self._log_ctr = self._phone_peak = 0

        else:
            # ── No faces detected ─────────────────────────────────────────
            # People can still be there with their heads down or turned away.
            face_hidden = people > 0
            self.metrics.update({
                "face_count":  0,
                "people_in_view": len(in_view),
                "status":      ("Too Far" if in_view else
                                "Face Hidden" if face_hidden else "No Face"),
                "emotion":     "N/A",
                "focus_score": 0.0,
                "ear":         0.0,
                "yaw":         0.0,
                "pitch":       0.0,
                "roll":        0.0,
                "boredom":     0.0,
                "phone_alerts": len(phones),
                "gaze":        "N/A",
                "gaze_state":  "N/A",
                "fps":         round(fps, 1),
                "face_data":   [],
            })
            # Heads bent over a phone hide the face, so still log phone sightings.
            self._phone_peak = max(self._phone_peak, len(phones))
            self._log_ctr += 1
            if self._log_ctr >= self._LOG_EVERY:
                if self._phone_peak:
                    self.logger.log(0.0, 0.0, 0.0, 0.0, "N/A", 0.0, "No Face", "N/A", 0.0,
                                    face_count=0, phone_alerts=self._phone_peak)
                self._log_ctr = self._phone_peak = 0

        # Students too far away for focus tracking still get a box and a name.
        for person in unmeasured:
            self._draw_person(frame, person["box"], person["name"])

        # Quality 75 cuts encode time by ~30 % versus 85 with imperceptible
        # visual difference at 1280×720 streamed over a local network.
        _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return jpg.tobytes()

    def get_metrics(self) -> dict:
        return dict(self.metrics)

    def export_session(self) -> str:
        return self.logger.export_csv()

    def get_session_report(self) -> dict:
        return self.logger.generate_report()

    def export_report(self) -> str:
        return self.logger.export_report_json()


    def retrain(self) -> dict:
        """Reload the enrolled students after one is added, edited or removed."""
        self._gallery = _load_gallery(self.identifier)
        return {"students": len(self._gallery.names)}

    def reset_attendance_cache(self) -> None:
        """Require fresh confirmations, e.g. when a new session starts."""
        self._streaks = {}

    def capture_enrollment_frame(self) -> str | None:
        with self._frame_lock:
            clean_frame = self._latest_clean_frame
        
        if clean_frame is None:
            return None
        
        import base64
        _, jpg = cv2.imencode(".jpg", clean_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(jpg.tobytes()).decode("ascii")

    def release(self) -> None:
        self.cap.release()
        self.landmarker.close()
