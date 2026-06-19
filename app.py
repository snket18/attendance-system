"""
app.py  --  Flask Server for Smart Classroom AI (Phase 1.5)
===========================================================
Routes:
  GET  /                 -> Dashboard UI
  GET  /video_feed       -> MJPEG stream
  GET  /data_stream      -> JSON metrics snapshot
  GET  /session_report   -> JSON session summary report
  POST /export_session   -> Save CSV log
  POST /export_report    -> Save JSON report
  POST /reset_session    -> Clear in-memory log

Author  : Smart Classroom AI
Version : 2.0.0  (Phase 1.5)
"""

import json
import time
import threading
from flask import Flask, Response, render_template, jsonify, stream_with_context, request
from camera import VideoCamera, list_available_cameras

app    = Flask(__name__)

camera = None
try:
    camera = VideoCamera(camera_index=0)   # index 0 = currently active webcam
except RuntimeError as e:
    print(f"\n{'='*55}")
    print(f" WARNING: {e}")
    print(f" Server will start but video feed will be unavailable.")
    print(f"{'='*55}\n")

_lock  = threading.Lock()


# ---------------------------------------------------------------------------
# Frame generator
# ---------------------------------------------------------------------------

def _no_camera_frame():
    import numpy as np, cv2
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, "No camera detected", (120, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
    cv2.putText(img, "Connect webcam & restart", (90, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()

def _gen():
    if camera is None:
        frame = _no_camera_frame()
        while True:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(1)
        return
    while True:
        frame = camera.get_frame()
        if frame is None:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/data_stream")
def data_stream():
    """
    Server-Sent Events stream that pushes live classroom metrics every 1 s.

    The browser connects once via EventSource('/data_stream') and receives
    a continuous push of JSON metric objects, eliminating the need for
    repeated polling requests.

    Event format (parsed by script.js applyMetrics):
      event: metrics
      data: {face_count, focus_score, emotion, gaze_state, boredom, fps, ...}
    """
    def _generate():
        while True:
            try:
                if camera is None:
                    yield f"event: error\ndata: {{\"msg\": \"No camera available\"}}\n\n"
                else:
                    metrics = camera.get_metrics()
                    payload = json.dumps(metrics)
                    yield f"event: metrics\ndata: {payload}\n\n"
            except Exception as e:
                yield f"event: error\ndata: {{\"msg\": \"{e}\"}}\n\n"
            time.sleep(1.0)

    return Response(
        stream_with_context(_generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control" : "no-cache",
            "X-Accel-Buffering": "no",    # disable nginx buffering if proxied
        },
    )


@app.route("/students")
def students():
    """List all enrolled students from DB."""
    from db import list_students
    return jsonify(list_students())


@app.route("/delete_student", methods=["POST"])
def delete_student():
    """Delete a student and all their photos from DB."""
    prn = request.get_json(force=True).get("prn", "").strip()
    if not prn:
        return jsonify({"error": "prn required"}), 400
    from db import delete_student as db_del
    count = db_del(prn)
    from camera import _load_known_faces
    camera._known_names, camera._known_prns, camera._recognizer, camera._recog_ready = _load_known_faces()
    return jsonify({"status": "ok", "deleted_photos": count})


@app.route("/attendance_history")
def attendance_history():
    """Return full attendance history from NeonDB."""
    try:
        from db import get_all_attendance_history
        return jsonify(get_all_attendance_history())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/cameras")
def cameras():
    """List available webcam indices on this machine."""
    available = list_available_cameras()
    return jsonify({"available_cameras": available})


@app.route("/session_report")
def session_report():
    """
    On-demand session summary for the Research Paper Results section.
    Returns JSON with focus stats, drowsiness alerts, gaze distribution,
    emotion distribution, boredom metrics, and attendance roster.
    """
    if camera is None:
        return jsonify({"error": "No camera available"}), 503
    return jsonify(camera.get_session_report())


@app.route("/attendance_live")
def attendance_live():
    """Lightweight endpoint: returns only the live attendance roster.

    Polled by the frontend every ~3 s to update the roster panel without
    triggering the full session-report computation.
    """
    if camera is None:
        return jsonify({"total_present": 0, "students": []}), 200
    roster = camera.logger.attendance_roster
    return jsonify({
        "total_present": len(roster),
        "students":      roster,
    })


@app.route("/capture_training", methods=["POST"])
def capture_training():
    """Capture current webcam frame, save to NeonDB, reload recognizer."""
    import cv2
    if camera is None:
        return jsonify({"error": "No camera"}), 503
    data = request.get_json(force=True)
    name = data.get("name", "").strip()
    prn  = data.get("prn", "").strip()
    if not name or not prn:
        return jsonify({"error": "name and prn required"}), 400

    ok, frame = camera.cap.read()
    if not ok or frame is None:
        return jsonify({"error": "Could not capture frame"}), 500

    # Detect face and crop it before saving
    import numpy as np
    from camera import _face_cascade, _CLAHE
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(detected) == 0:
        return jsonify({"error": "No face detected in frame. Look directly at the camera."}), 400

    detected = sorted(detected, key=lambda r: r[2]*r[3], reverse=True)
    x, y, w, h = detected[0]
    # Add padding around face
    pad = int(max(w, h) * 0.2)
    fh, fw = frame.shape[:2]
    x1 = max(0, x - pad); y1 = max(0, y - pad)
    x2 = min(fw, x + w + pad); y2 = min(fh, y + h + pad)
    face_crop = frame[y1:y2, x1:x2]

    _, buf = cv2.imencode(".jpg", face_crop)
    image_bytes = buf.tobytes()

    # Save to NeonDB
    from db import add_student_photo, list_students
    row_id = add_student_photo(name, prn, image_bytes)

    # Reload face recognizer from DB
    from camera import _load_known_faces
    camera._known_names, camera._known_prns, camera._recognizer, camera._recog_ready = _load_known_faces()

    # Get updated photo count for this student
    students = list_students()
    count = next((s["photo_count"] for s in students if s["prn"] == prn), 1)

    return jsonify({"status": "ok", "id": row_id, "photo_count": count, "name": name})


@app.route("/export_session", methods=["POST"])
def export_session():
    if camera is None:
        return jsonify({"error": "No camera available"}), 503
    path = camera.export_session()
    return jsonify({"status": "ok", "file": path})


@app.route("/export_report", methods=["POST"])
def export_report():
    """Export the session summary report as a JSON file."""
    if camera is None:
        return jsonify({"error": "No camera available"}), 503
    path = camera.export_report()
    try:
        from db import save_report
        report = camera.logger.generate_report()
        save_report(report)
    except Exception as e:
        print(f"[db] report save skipped: {e}")
    return jsonify({"status": "ok", "file": path})


@app.route("/reset_session", methods=["POST"])
def reset_session():
    if camera is None:
        return jsonify({"error": "No camera available"}), 503
    camera.logger.clear()
    return jsonify({"status": "ok", "message": "Session cleared."})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print(" Smart Classroom AI - Phase 1.5")
    print(" Dashboard -> http://127.0.0.1:5001")
    print("=" * 55)
    try:
        app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
    finally:
        if camera is not None:
            camera.release()
