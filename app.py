"""
app.py  --  Flask Server for Smart Classroom AI (Phase 2.0)
===========================================================
Routes:
  GET  /                       -> Dashboard UI
  GET  /video_feed             -> MJPEG stream
  GET  /data_stream            -> SSE metrics
  GET  /attendance_live        -> Present students + everyone enrolled
  PUT/DELETE /api/attendance/<prn> -> Teacher marks / unmarks a student
  GET  /session_report         -> JSON summary for active session
  POST /export_session         -> Download CSV of the current / last session
  POST /export_report          -> Download JSON report of the same
  POST /reset_session          -> End any active session + clear live data

  -- Session Control --
  POST /api/session/start      -> Create SessionLog row, bind camera logger
  POST /api/session/end        -> Stamp ended_at, unbind logger

  -- Teachers & Subjects (Admin) --
  GET/POST /api/teachers       -> List / create teachers
  PUT/DELETE /api/teachers/<id> -> Edit / delete teacher
  GET/POST /api/subjects       -> List / create subjects
  PUT/DELETE /api/subjects/<id> -> Edit / delete subject

  -- Timetable --
  GET/POST /api/timetable      -> List / create timetable slots
  PUT/DELETE /api/timetable/<id> -> Edit / delete slot
  GET      /api/timetable/current -> Slot running right now, if any

  -- History --
  GET /sessions                -> Sessions UI
  GET /api/sessions            -> List all sessions
  GET /api/sessions/<id>       -> Report + present / absent sheet for one session
  GET /api/sessions/<id>/attendance.csv -> Attendance sheet (?division=F optional)

  -- Enrollment --
  GET  /enroll                 -> Enrollment UI
  POST /enroll_capture         -> Capture webcam frame
  POST /enroll_save            -> Save images + retrain
  GET  /enrolled_students      -> List enrolled students
  GET  /api/students/<prn>/photo -> Small face picture
  PUT/DELETE /api/students/<prn> -> Edit details / remove student and photos
  GET  /cameras                -> Available webcam indices

  -- Admin UI --
  GET  /admin                  -> Teacher / Subject / Timetable setup page
"""

import base64
import csv
import io
import json
import os
import re
import sys
import time
import threading
from datetime import datetime
from collections import Counter
from functools import lru_cache

import cv2

from flask import Flask, Response, render_template, jsonify, stream_with_context, request, send_file

# ── SQLAlchemy setup ────────────────────────────────────────────────────────
from extensions import db
from models import Teacher, Subject, Timetable, SessionLog, AttendanceRecord, MetricsLog

# Workaround for MediaPipe non-ASCII path crash on Windows
_orig_argv0 = sys.argv[0]
sys.argv[0] = sys.executable

from camera import (VideoCamera, list_available_cameras,
                    _PROFILES_DIR, _load_student_info, _save_student_info,
                    _DB_PATH, delete_profile_photos, profile_photos,
                    summarize_metrics)

sys.argv[0] = _orig_argv0


# ---------------------------------------------------------------------------
# App + DB init
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"]        = f"sqlite:///{_DB_PATH}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)

with app.app_context():
    db.create_all()
    print("[db] All tables created / verified.")

    # create_all() never alters existing tables, so add newer columns by hand.
    _cols = {row[1] for row in db.session.execute(db.text("PRAGMA table_info(metrics_logs)"))}
    if "phone_alerts" not in _cols:
        db.session.execute(db.text("ALTER TABLE metrics_logs ADD COLUMN phone_alerts INTEGER DEFAULT 0"))
        db.session.commit()

    _cols = {row[1] for row in db.session.execute(db.text("PRAGMA table_info(session_logs)"))}
    if "roster" not in _cols:
        db.session.execute(db.text("ALTER TABLE session_logs ADD COLUMN roster TEXT DEFAULT '[]'"))
        db.session.commit()

    # Close sessions left open by a crash or restart, at their last known activity.
    for _s in SessionLog.query.filter_by(ended_at=None).all():
        _last = _s.metrics.order_by(MetricsLog.timestamp.desc()).first()
        _s.ended_at = _last.timestamp if _last else _s.started_at
    db.session.commit()

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
try:
    camera = VideoCamera(camera_index=0)
except RuntimeError as e:
    print(f"\n{'='*55}\n ERROR: {e}\n Connect your webcam and restart.\n{'='*55}\n")
    raise

_lock = threading.Lock()

# The running session: {id, teacher_id, subject_id, started_at} or None.
# Replaced as a whole under _lock, never mutated, so readers need no lock.
_active_session: dict | None = None


def _enrolled_json() -> str:
    return json.dumps(list(_load_student_info().values()))


def _finish_active_session() -> SessionLog | None:
    """Stop recording and stamp ended_at. Caller must hold _lock."""
    global _active_session
    if _active_session is None:
        return None
    camera.logger.unbind_session()
    session_log = db.session.get(SessionLog, _active_session["id"])
    if session_log:
        session_log.ended_at = datetime.now()
        session_log.roster   = _enrolled_json()     # includes anyone added during class
        db.session.commit()
    _active_session = None
    return session_log


# ---------------------------------------------------------------------------
# Frame generator
# ---------------------------------------------------------------------------
def _gen():
    while True:
        frame = camera.get_frame()
        if frame is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.03)


# ---------------------------------------------------------------------------
# Core dashboard routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/data_stream")
def data_stream():
    def _generate():
        while True:
            try:
                metrics = camera.get_metrics()
                active = _active_session
                metrics["session"] = active and {
                    "id":          active["id"],
                    "teacher_id":  active["teacher_id"],
                    "subject_id":  active["subject_id"],
                    "elapsed_sec": int((datetime.now() - active["started_at"]).total_seconds()),
                }
                payload = json.dumps(metrics)
                yield f"event: metrics\ndata: {payload}\n\n"
            except Exception as e:
                yield f"event: error\ndata: {{\"msg\": \"{e}\"}}\n\n"
            time.sleep(1.0)

    return Response(
        stream_with_context(_generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/cameras")
def cameras():
    return jsonify({"available_cameras": list_available_cameras()})


@app.route("/attendance_live")
def attendance_live():
    roster = camera.logger.attendance_roster
    return jsonify({"total_present": len(roster), "students": roster,
                    "enrolled": list(_load_student_info().values()),
                    "has_session": camera.logger.has_session})


@app.route("/api/attendance/<prn>", methods=["PUT", "DELETE"])
def correct_attendance(prn):
    """Let the teacher fix what the camera got wrong in the running session."""
    if request.method == "DELETE":
        done = camera.logger.remove_attendance(prn)
    else:
        info = _load_student_info().get(prn)
        if info is None:
            return jsonify({"status": "error", "msg": "Student not found."}), 404
        done = camera.logger.mark_present(info["name"], prn, info.get("roll_no", ""), by_teacher=True)
    if not done:
        return jsonify({"status": "error", "msg": "Start a session first."}), 409
    return jsonify({"status": "ok"})


@app.route("/session_report")
def session_report():
    return jsonify(camera.get_session_report())


@app.route("/export_session", methods=["POST"])
def export_session():
    if not camera.logger.records:
        return jsonify({"status": "error", "msg": "Nothing to export yet. Start a session first."}), 409
    return send_file(camera.export_session(), as_attachment=True)


@app.route("/export_report", methods=["POST"])
def export_report():
    if not camera.logger.records:
        return jsonify({"status": "error", "msg": "Nothing to export yet. Start a session first."}), 409
    return send_file(camera.export_report(), as_attachment=True)


@app.route("/reset_session", methods=["POST"])
def reset_session():
    with _lock:
        _finish_active_session()
        camera.logger.clear()
        camera.reset_attendance_cache()
    return jsonify({"status": "ok", "message": "Session cleared."})


# ---------------------------------------------------------------------------
# Session Control
# ---------------------------------------------------------------------------
@app.route("/api/session/start", methods=["POST"])
def session_start():
    global _active_session
    data         = request.get_json(force=True)
    teacher_id   = data.get("teacher_id")
    subject_id   = data.get("subject_id")
    timetable_id = data.get("timetable_id")
    notes        = data.get("notes", "")

    # Validate teacher / subject exist
    teacher = db.session.get(Teacher, teacher_id) if teacher_id else None
    subject = db.session.get(Subject, subject_id) if subject_id else None
    if not teacher or not subject:
        return jsonify({"status": "error", "msg": "Select a valid teacher and subject."}), 400

    # Link the timetable slot only if it really is for this teacher and subject.
    slot = db.session.get(Timetable, timetable_id) if timetable_id else None
    if slot and (slot.teacher_id, slot.subject_id) != (teacher.id, subject.id):
        slot = None

    with _lock:
        if _active_session is not None:
            return jsonify({"status": "error", "msg": "A session is already running. End it first."}), 409

        session_log = SessionLog(
            timetable_id = slot.id if slot else None,
            teacher_id   = teacher.id,
            subject_id   = subject.id,
            notes        = notes,
            started_at   = datetime.now(),
            roster       = _enrolled_json(),
        )
        db.session.add(session_log)
        db.session.commit()

        # Bind first, then clear the caches: students already in view are
        # re-confirmed and marked in the new session.
        camera.logger.bind_session(session_log.id)
        camera.reset_attendance_cache()
        _active_session = {
            "id":         session_log.id,
            "teacher_id": teacher.id,
            "subject_id": subject.id,
            "started_at": session_log.started_at,
        }

    return jsonify({
        "status":     "ok",
        "session_id": session_log.id,
        "teacher":    teacher.name,
        "subject":    subject.name,
        "teacher_id": teacher.id,
        "subject_id": subject.id,
        "started_at": session_log.started_at.strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/api/session/end", methods=["POST"])
def session_end():
    with _lock:
        session_log = _finish_active_session()
    if session_log is None:
        return jsonify({"status": "error", "msg": "No active session."}), 400

    return jsonify({"status": "ok", "session_id": session_log.id,
                    "ended_at": session_log.ended_at.strftime("%Y-%m-%d %H:%M:%S")})


# ---------------------------------------------------------------------------
# Teachers API
# ---------------------------------------------------------------------------
def _in_use_error(kind: str, row):
    """Return a 409 response when a teacher/subject cannot be deleted yet."""
    slots  = row.timetables.count()
    active = _active_session
    if slots:
        msg = f"{row.name} is used in {slots} timetable slot(s). Delete those first."
    elif active and active[f"{kind}_id"] == row.id:
        msg = f"{row.name} is in the running session. End it first."
    else:
        return None
    return jsonify({"status": "error", "msg": msg}), 409


@app.route("/api/teachers", methods=["GET", "POST"])
def teachers():
    if request.method == "GET":
        return jsonify({"teachers": [t.to_dict() for t in Teacher.query.all()]})

    return _save_teacher(Teacher())


def _save_teacher(t: Teacher):
    """Fill *t* from the request and save it, whether it is new or existing."""
    is_new = t.id is None
    data  = request.get_json(force=True)
    name  = data.get("name", "").strip()
    email = data.get("email", "").strip()

    if not name or not email:
        return jsonify({"status": "error", "msg": "Name and email required."}), 400
    same = Teacher.query.filter_by(email=email).first()
    if same and same is not t:
        return jsonify({"status": "error", "msg": "Email already exists."}), 409

    t.name, t.email, t.department = name, email, data.get("department", "").strip()
    db.session.add(t); db.session.commit()
    return jsonify({"status": "ok", "teacher": t.to_dict()}), 201 if is_new else 200


@app.route("/api/teachers/<int:tid>", methods=["PUT", "DELETE"])
def edit_teacher(tid):
    t = Teacher.query.get_or_404(tid)
    if request.method == "PUT":
        return _save_teacher(t)
    if err := _in_use_error("teacher", t):
        return err
    db.session.delete(t); db.session.commit()
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------------
# Subjects API
# ---------------------------------------------------------------------------
@app.route("/api/subjects", methods=["GET", "POST"])
def subjects():
    if request.method == "GET":
        return jsonify({"subjects": [s.to_dict() for s in Subject.query.all()]})

    return _save_subject(Subject())


def _save_subject(s: Subject):
    """Fill *s* from the request and save it, whether it is new or existing."""
    is_new = s.id is None
    data = request.get_json(force=True)
    name = data.get("name", "").strip()
    code = data.get("code", "").strip()

    if not name or not code:
        return jsonify({"status": "error", "msg": "Name and code required."}), 400
    same = Subject.query.filter_by(code=code).first()
    if same and same is not s:
        return jsonify({"status": "error", "msg": "Subject code already exists."}), 409

    s.name, s.code = name, code
    db.session.add(s); db.session.commit()
    return jsonify({"status": "ok", "subject": s.to_dict()}), 201 if is_new else 200


@app.route("/api/subjects/<int:sid>", methods=["PUT", "DELETE"])
def edit_subject(sid):
    s = Subject.query.get_or_404(sid)
    if request.method == "PUT":
        return _save_subject(s)
    if err := _in_use_error("subject", s):
        return err
    db.session.delete(s); db.session.commit()
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------------
# Timetable API
# ---------------------------------------------------------------------------
@app.route("/api/timetable", methods=["GET", "POST"])
def timetable():
    if request.method == "GET":
        return jsonify({"timetable": [sl.to_dict() for sl in Timetable.query.all()]})

    return _save_slot(Timetable())


def _save_slot(slot: Timetable):
    """Fill *slot* from the request and save it, whether it is new or existing."""
    is_new      = slot.id is None
    data        = request.get_json(force=True)
    teacher_id  = data.get("teacher_id")
    subject_id  = data.get("subject_id")
    day         = data.get("day_of_week", "").strip()
    start_time  = data.get("start_time", "").strip()
    end_time    = data.get("end_time",   "").strip()
    room        = data.get("room", "").strip()

    if not all([teacher_id, subject_id, day, start_time, end_time]):
        return jsonify({"status": "error",
                        "msg": "teacher_id, subject_id, day_of_week, start_time, end_time required."}), 400

    if day not in _DAYS or not all(re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", t) for t in (start_time, end_time)):
        return jsonify({"status": "error", "msg": "Choose a valid day and times."}), 400

    if start_time >= end_time:
        return jsonify({"status": "error", "msg": "End time must be after start time."}), 400

    Teacher.query.get_or_404(teacher_id)
    Subject.query.get_or_404(subject_id)

    slot.teacher_id, slot.subject_id = teacher_id, subject_id
    slot.day_of_week, slot.start_time, slot.end_time = day, start_time, end_time
    slot.room = room
    db.session.add(slot); db.session.commit()
    return jsonify({"status": "ok", "slot": slot.to_dict()}), 201 if is_new else 200


_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


@app.route("/api/timetable/current", methods=["GET"])
def current_timetable_slot():
    now  = datetime.now()
    time_now = now.strftime("%H:%M")
    slot = (Timetable.query
            .filter(Timetable.day_of_week == _DAYS[now.weekday()],
                    Timetable.start_time <= time_now,
                    Timetable.end_time   >  time_now)
            .order_by(Timetable.start_time.desc()).first())
    return jsonify({"slot": slot.to_dict() if slot else None})


@app.route("/api/timetable/<int:tid>", methods=["PUT", "DELETE"])
def edit_timetable(tid):
    slot = Timetable.query.get_or_404(tid)
    if request.method == "PUT":
        return _save_slot(slot)
    # SQLite can reuse ids, so past sessions must not keep pointing at this one.
    SessionLog.query.filter_by(timetable_id=tid).update({"timetable_id": None})
    db.session.delete(slot); db.session.commit()
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------------
# Session History API
# ---------------------------------------------------------------------------
def _attendance_sheet(s: SessionLog) -> list[dict]:
    """Return one row per student, present or absent, ordered by roll number."""
    active = _active_session
    if active and active["id"] == s.id:
        roster = list(_load_student_info().values())
    else:
        roster = json.loads(s.roster or "[]")
    sheet = {r["prn"]: {"name": r["name"], "prn": r["prn"], "roll_no": r.get("roll_no", ""),
                        "division": r.get("division", ""), "present": False, "marked_at": None}
             for r in roster}
    for a in s.attendance:
        row = sheet.setdefault(a.student_prn, {"name": a.student_name, "prn": a.student_prn,
                                               "roll_no": a.student_roll_no or "", "division": ""})
        row.update(present=True, marked_at=a.marked_at.strftime("%Y-%m-%d %H:%M:%S"))

    def roll_order(row):
        roll = row["roll_no"]
        return (row["division"], 0, int(roll), "") if roll.isdecimal() else (row["division"], 1, 0, roll or row["name"])
    return sorted(sheet.values(), key=roll_order)


@app.route("/sessions")
def sessions_page():
    return render_template("sessions.html")


@app.route("/api/sessions/<int:sid>/attendance.csv")
def attendance_csv(sid):
    s = SessionLog.query.get_or_404(sid)
    division = request.args.get("division", "")

    def cell(value):
        # Spreadsheets run cells starting with these as formulas.
        return "'" + value if value[:1] in ("=", "+", "-", "@") else value

    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Roll No", "Name", "PRN", "Division", "Status", "Marked At"])
    for r in _attendance_sheet(s):
        if division and r["division"] != division:
            continue
        writer.writerow([cell(r["roll_no"]), cell(r["name"]), r["prn"], cell(r["division"]),
                         "Present" if r["present"] else "Absent", r["marked_at"] or ""])

    subject = re.sub(r"[^A-Za-z0-9]+", "-", s.subject.name if s.subject else "").strip("-") or "class"
    suffix  = re.sub(r"[^A-Za-z0-9]+", "-", f"_{division}" if division else "").strip("-")
    name = f"attendance_{subject}_{s.started_at:%Y-%m-%d_%H%M}{'_' + suffix if suffix else ''}.csv"
    # The BOM makes Excel read names in any language correctly.
    return Response(out.getvalue().encode("utf-8-sig"), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.route("/api/sessions", methods=["GET"])
def list_sessions():
    sessions = SessionLog.query.order_by(SessionLog.started_at.desc()).all()
    result = []
    for s in sessions:
        d = s.to_dict()
        sheet = _attendance_sheet(s)
        d["attendance_count"] = sum(r["present"] for r in sheet)
        d["student_count"]    = len(sheet)
        d["metrics_count"]    = s.metrics.count()
        result.append(d)
    return jsonify({"sessions": result})


@app.route("/api/sessions/<int:sid>", methods=["GET"])
def session_detail(sid):
    s = SessionLog.query.get_or_404(sid)

    attendance = [a.to_dict() for a in s.attendance.all()]
    metrics_qs = s.metrics.all()

    measured = (summarize_metrics([m.to_dict() for m in metrics_qs]) if metrics_qs
                else {"error": "No engagement data was recorded for this session."})
    report = {
        "generated_at":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "session_log_id":       s.id,
        "session_duration_sec": s.duration_seconds,
        **measured,
        "attendance": {
            "total_present": len(attendance),
            "students":      attendance,
        },
    }

    return jsonify({
        "session":    s.to_dict(),
        "report":     report,
        "sheet":      _attendance_sheet(s),
    })


# ---------------------------------------------------------------------------
# Enrollment routes
# ---------------------------------------------------------------------------
@app.route("/enroll")
def enroll_page():
    return render_template("enroll.html")


@app.route("/enroll_capture", methods=["POST"])
def enroll_capture():
    b64 = camera.capture_enrollment_frame()
    if b64 is None:
        return jsonify({"status": "error", "msg": "Could not read frame."}), 500
    problem = camera.identifier.photo_problem(base64.b64decode(b64))
    if problem:
        return jsonify({"status": "error", "msg": problem}), 422
    return jsonify({"status": "ok", "image": b64})


@app.route("/enroll_save", methods=["POST"])
def enroll_save():
    data     = request.get_json(force=True)
    name     = data.get("name",     "").strip()
    roll_no  = data.get("roll_no",  "").strip()
    division = data.get("division", "").strip()
    prn      = data.get("prn",      "").strip()
    images   = data.get("images",   [])

    if not name or not prn:
        return jsonify({"status": "error", "msg": "Name and PRN are required."}), 400
    if not images:
        return jsonify({"status": "error", "msg": "At least one image is required."}), 400
    # The PRN becomes part of the photo file name (name_prn_index.jpg).
    if not re.fullmatch(r"[A-Za-z0-9]+", prn):
        return jsonify({"status": "error", "msg": "PRN can contain only letters and digits."}), 400

    photos, problem = [], None
    for b64_str in images:
        try:
            photo = base64.b64decode(b64_str)
        except ValueError:
            continue
        photo_problem = camera.identifier.photo_problem(photo)
        if photo_problem:
            problem = photo_problem
        else:
            photos.append(photo)
    if not photos:
        return jsonify({"status": "error", "msg": problem or "No readable photos."}), 422

    existing = _load_student_info().get(prn)
    if existing and existing["name"].lower() != name.lower():
        return jsonify({"status": "error",
                        "msg": f"PRN {prn} already belongs to {existing['name']}."}), 409

    if data.get("replace"):
        delete_profile_photos(prn)
    os.makedirs(_PROFILES_DIR, exist_ok=True)
    safe_name = re.sub(r"[\W_]+", "-", name).strip("-").lower() or "student"

    for idx, photo in enumerate(photos, start=1):
        with open(os.path.join(_PROFILES_DIR, f"{safe_name}_{prn}_{idx}.jpg"), "wb") as fh:
            fh.write(photo)

    info = _load_student_info()
    info[prn] = {"name": name, "roll_no": roll_no, "division": division, "prn": prn}
    _save_student_info(info)

    result = camera.retrain()
    return jsonify({"status": "ok", "images_saved": len(photos), "students": result["students"]})


@app.route("/enrolled_students")
def enrolled_students():
    photos = profile_photos()
    result = []
    for s in _load_student_info().values():
        paths = photos.get(s["prn"], [])
        version = int(os.path.getmtime(paths[0])) if paths else 0
        result.append({**s, "photo_count": len(paths),
                       "photo": f"/api/students/{s['prn']}/photo?v={version}" if paths else None})
    return jsonify({"students": result})


@lru_cache(maxsize=512)
def _thumbnail(path: str, mtime: float) -> bytes | None:
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.imencode(".jpg", camera.identifier.thumbnail(img))[1].tobytes()


@app.route("/api/students/<prn>/photo")
def student_photo(prn):
    paths = profile_photos().get(prn)
    jpg = _thumbnail(paths[0], os.path.getmtime(paths[0])) if paths else None
    if jpg is None:
        return jsonify({"status": "error", "msg": "No photo."}), 404
    return Response(jpg, mimetype="image/jpeg",
                    headers={"Cache-Control": "private, max-age=86400"})


@app.route("/api/students/<prn>", methods=["PUT", "DELETE"])
def student(prn):
    info = _load_student_info()
    if prn not in info:
        return jsonify({"status": "error", "msg": "Student not found."}), 404

    if request.method == "DELETE":
        delete_profile_photos(prn)      # needs the PRN still listed to parse file names
        del info[prn]
    else:
        data = request.get_json(force=True)
        name = data.get("name", "").strip()
        if not name:
            return jsonify({"status": "error", "msg": "Name is required."}), 400
        info[prn].update(name=name,
                         roll_no=data.get("roll_no", "").strip(),
                         division=data.get("division", "").strip())
    _save_student_info(info)
    camera.retrain()
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------------
# Admin UI
# ---------------------------------------------------------------------------
@app.route("/admin")
def admin_page():
    return render_template("admin.html")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 55)
    print(" Smart Classroom AI - Phase 2.0")
    print(" Dashboard -> http://127.0.0.1:5001")
    print(" Admin     -> http://127.0.0.1:5001/admin")
    print("=" * 55)
    try:
        app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
    finally:
        camera.release()
