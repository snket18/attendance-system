"""
app.py  --  Flask Server for Smart Classroom AI (Phase 2.0)
===========================================================
Routes:
  GET  /                       -> Dashboard UI
  GET  /video_feed             -> MJPEG stream
  GET  /data_stream            -> SSE metrics
  GET  /attendance_live        -> Live attendance roster (active session)
  GET  /session_report         -> JSON summary for active session
  POST /export_session         -> Save CSV from active session
  POST /export_report          -> Save JSON report
  POST /reset_session          -> Clear in-memory log + unbind session

  -- Session Control --
  POST /api/session/start      -> Create SessionLog row, bind camera logger
  POST /api/session/end        -> Stamp ended_at, unbind logger

  -- Teachers & Subjects (Admin) --
  GET/POST /api/teachers       -> List / create teachers
  DELETE   /api/teachers/<id>  -> Delete teacher
  GET/POST /api/subjects       -> List / create subjects
  DELETE   /api/subjects/<id>  -> Delete subject

  -- Timetable --
  GET/POST /api/timetable      -> List / create timetable slots
  DELETE   /api/timetable/<id> -> Delete slot

  -- History --
  GET /api/sessions            -> List all past sessions
  GET /api/sessions/<id>       -> Full report for one session (from DB)

  -- Enrollment --
  GET  /enroll                 -> Enrollment UI
  POST /enroll_capture         -> Capture webcam frame
  POST /enroll_save            -> Save images + retrain
  GET  /enrolled_students      -> List enrolled students
  GET  /cameras                -> Available webcam indices

  -- Admin UI --
  GET  /admin                  -> Teacher / Subject / Timetable setup page
"""

import base64
import json
import os
import sys
import time
import threading
from datetime import datetime
from collections import Counter

from flask import Flask, Response, render_template, jsonify, stream_with_context, request

# ── SQLAlchemy setup ────────────────────────────────────────────────────────
from extensions import db
from models import Teacher, Subject, Timetable, SessionLog, AttendanceRecord, MetricsLog

# Workaround for MediaPipe non-ASCII path crash on Windows
_orig_argv0 = sys.argv[0]
sys.argv[0] = sys.executable

from camera import (VideoCamera, list_available_cameras,
                    _PROFILES_DIR, _load_student_info, _save_student_info,
                    _DB_PATH)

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

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
try:
    camera = VideoCamera(camera_index=0)
except RuntimeError as e:
    print(f"\n{'='*55}\n ERROR: {e}\n Connect your webcam and restart.\n{'='*55}\n")
    raise

_lock = threading.Lock()

# Active SessionLog id (None = no session running)
_active_session_id: int | None = None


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
                metrics["session_id"]     = _active_session_id
                metrics["session_active"] = _active_session_id is not None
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
    return jsonify({"total_present": len(roster), "students": roster})


@app.route("/session_report")
def session_report():
    return jsonify(camera.get_session_report())


@app.route("/export_session", methods=["POST"])
def export_session():
    path = camera.export_session()
    return jsonify({"status": "ok", "file": path})


@app.route("/export_report", methods=["POST"])
def export_report():
    path = camera.export_report()
    return jsonify({"status": "ok", "file": path})


@app.route("/reset_session", methods=["POST"])
def reset_session():
    global _active_session_id
    _active_session_id = None
    camera.logger.clear()
    return jsonify({"status": "ok", "message": "Session cleared."})


# ---------------------------------------------------------------------------
# Session Control
# ---------------------------------------------------------------------------
@app.route("/api/session/start", methods=["POST"])
def session_start():
    global _active_session_id
    data         = request.get_json(force=True)
    teacher_id   = data.get("teacher_id")
    subject_id   = data.get("subject_id")
    timetable_id = data.get("timetable_id")
    notes        = data.get("notes", "")

    # Validate teacher / subject exist
    teacher = Teacher.query.get(teacher_id) if teacher_id else None
    subject = Subject.query.get(subject_id) if subject_id else None

    session_log = SessionLog(
        timetable_id = timetable_id,
        teacher_id   = teacher.id  if teacher else None,
        subject_id   = subject.id  if subject else None,
        notes        = notes,
        started_at   = datetime.utcnow(),
    )
    db.session.add(session_log)
    db.session.commit()

    _active_session_id = session_log.id
    camera.logger.bind_session(session_log.id)

    return jsonify({
        "status":     "ok",
        "session_id": session_log.id,
        "teacher":    teacher.name if teacher else None,
        "subject":    subject.name if subject else None,
        "started_at": session_log.started_at.strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/api/session/end", methods=["POST"])
def session_end():
    global _active_session_id
    if _active_session_id is None:
        return jsonify({"status": "error", "msg": "No active session."}), 400

    session_log = SessionLog.query.get(_active_session_id)
    if session_log:
        session_log.ended_at = datetime.utcnow()
        db.session.commit()

    camera.logger.unbind_session()
    sid = _active_session_id
    _active_session_id = None

    return jsonify({"status": "ok", "session_id": sid,
                    "ended_at": session_log.ended_at.strftime("%Y-%m-%d %H:%M:%S")
                    if session_log and session_log.ended_at else None})


# ---------------------------------------------------------------------------
# Teachers API
# ---------------------------------------------------------------------------
@app.route("/api/teachers", methods=["GET", "POST"])
def teachers():
    if request.method == "GET":
        return jsonify({"teachers": [t.to_dict() for t in Teacher.query.all()]})

    data = request.get_json(force=True)
    name  = data.get("name", "").strip()
    email = data.get("email", "").strip()
    dept  = data.get("department", "").strip()

    if not name or not email:
        return jsonify({"status": "error", "msg": "Name and email required."}), 400
    if Teacher.query.filter_by(email=email).first():
        return jsonify({"status": "error", "msg": "Email already exists."}), 409

    t = Teacher(name=name, email=email, department=dept)
    db.session.add(t); db.session.commit()
    return jsonify({"status": "ok", "teacher": t.to_dict()}), 201


@app.route("/api/teachers/<int:tid>", methods=["DELETE"])
def delete_teacher(tid):
    t = Teacher.query.get_or_404(tid)
    db.session.delete(t); db.session.commit()
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------------
# Subjects API
# ---------------------------------------------------------------------------
@app.route("/api/subjects", methods=["GET", "POST"])
def subjects():
    if request.method == "GET":
        return jsonify({"subjects": [s.to_dict() for s in Subject.query.all()]})

    data = request.get_json(force=True)
    name = data.get("name", "").strip()
    code = data.get("code", "").strip()

    if not name or not code:
        return jsonify({"status": "error", "msg": "Name and code required."}), 400
    if Subject.query.filter_by(code=code).first():
        return jsonify({"status": "error", "msg": "Subject code already exists."}), 409

    s = Subject(name=name, code=code)
    db.session.add(s); db.session.commit()
    return jsonify({"status": "ok", "subject": s.to_dict()}), 201


@app.route("/api/subjects/<int:sid>", methods=["DELETE"])
def delete_subject(sid):
    s = Subject.query.get_or_404(sid)
    db.session.delete(s); db.session.commit()
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------------
# Timetable API
# ---------------------------------------------------------------------------
@app.route("/api/timetable", methods=["GET", "POST"])
def timetable():
    if request.method == "GET":
        return jsonify({"timetable": [sl.to_dict() for sl in Timetable.query.all()]})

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

    Teacher.query.get_or_404(teacher_id)
    Subject.query.get_or_404(subject_id)

    slot = Timetable(teacher_id=teacher_id, subject_id=subject_id,
                     day_of_week=day, start_time=start_time,
                     end_time=end_time, room=room)
    db.session.add(slot); db.session.commit()
    return jsonify({"status": "ok", "slot": slot.to_dict()}), 201


@app.route("/api/timetable/<int:tid>", methods=["DELETE"])
def delete_timetable(tid):
    slot = Timetable.query.get_or_404(tid)
    db.session.delete(slot); db.session.commit()
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------------
# Session History API
# ---------------------------------------------------------------------------
@app.route("/api/sessions", methods=["GET"])
def list_sessions():
    sessions = SessionLog.query.order_by(SessionLog.started_at.desc()).all()
    result = []
    for s in sessions:
        d = s.to_dict()
        d["attendance_count"] = s.attendance.count()
        d["metrics_count"]    = s.metrics.count()
        result.append(d)
    return jsonify({"sessions": result})


@app.route("/api/sessions/<int:sid>", methods=["GET"])
def session_detail(sid):
    s = SessionLog.query.get_or_404(sid)

    attendance = [a.to_dict() for a in s.attendance.all()]
    metrics_qs = s.metrics.all()

    if not metrics_qs:
        report = {"error": "No metrics recorded for this session."}
    else:
        from collections import Counter as _Counter
        import numpy as _np

        fs    = [m.focus_score for m in metrics_qs]
        emos  = [m.emotion     for m in metrics_qs]
        ears  = [m.ear         for m in metrics_qs]
        bored = [m.boredom     for m in metrics_qs]
        stats = [m.status      for m in metrics_qs]
        n     = len(metrics_qs)

        drowsy, run = 0, 0
        for e in ears:
            if e < 0.21:
                run += 1
                if run == 3: drowsy += 1
            else:
                run = 0

        emo_cnt = _Counter(emos)
        report = {
            "generated_at":        datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "session_log_id":      s.id,
            "session_duration_sec": s.duration_seconds,
            "total_records":       n,
            "focus": {
                "mean":           round(sum(fs) / n, 2),
                "max":            round(max(fs), 2),
                "min":            round(min(fs), 2),
                "std":            round(float(_np.std(fs)), 2),
                "pct_focused":    round(stats.count("Focused")    / n * 100, 1),
                "pct_distracted": round(stats.count("Distracted") / n * 100, 1),
            },
            "drowsiness_alerts": drowsy,
            "emotion": {
                "peak":         emo_cnt.most_common(1)[0][0] if emo_cnt else "N/A",
                "distribution": {k: round(v / n * 100, 1) for k, v in emo_cnt.items()},
            },
            "boredom": {
                "mean": round(sum(bored) / n, 3),
                "max":  round(max(bored), 3),
            },
            "attendance": {
                "total_present": len(attendance),
                "students":      attendance,
            },
        }

    return jsonify({
        "session":    s.to_dict(),
        "report":     report,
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

    os.makedirs(_PROFILES_DIR, exist_ok=True)
    safe_name   = name.replace(" ", "-").lower()
    saved_count = 0

    for idx, b64_str in enumerate(images, start=1):
        try:
            img_bytes = base64.b64decode(b64_str)
            fname     = f"{safe_name}_{prn}_{idx}.jpg"
            fpath     = os.path.join(_PROFILES_DIR, fname)
            with open(fpath, "wb") as fh:
                fh.write(img_bytes)
            saved_count += 1
        except Exception as exc:
            print(f"[enroll] Failed to save image {idx}: {exc}")

    info = _load_student_info()
    info[prn] = {"name": name, "roll_no": roll_no, "division": division, "prn": prn}
    _save_student_info(info)

    result = camera.retrain()
    return jsonify({"status": "ok", "images_saved": saved_count, "students": result["students"]})


@app.route("/enrolled_students")
def enrolled_students():
    info = _load_student_info()
    return jsonify({"students": list(info.values())})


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
