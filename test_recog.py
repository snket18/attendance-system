"""Quick test: open webcam, capture 1 frame, run LBPH recognition, print result."""
import cv2
import time
from camera import _load_known_faces, _face_cascade, _CLAHE, _LBPH_THRESHOLD

print("Loading recognizer from DB...")
names, prns, recognizer, ready = _load_known_faces()
print(f"Ready={ready}  Students={names}")

if not ready:
    print("ERROR: recognizer not ready. Check DB connection.")
    exit(1)

cap = cv2.VideoCapture(0)
time.sleep(1.5)  # warm up
print("Camera open. Capturing frame...")

best = None
for _ in range(30):
    ok, frame = cap.read()
    if ok and frame is not None:
        best = frame
        break
    time.sleep(0.05)

cap.release()

if best is None:
    print("ERROR: could not read frame from camera")
    exit(1)

gray = cv2.cvtColor(best, cv2.COLOR_BGR2GRAY)
faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
print(f"Faces detected: {len(faces)}")

if len(faces) == 0:
    print("No face found in frame — make sure you are in front of the camera.")
    exit(1)

faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
x, y, w, h = faces[0]
crop = gray[y:y+h, x:x+w]
crop = cv2.resize(crop, (200, 200))
crop = _CLAHE.apply(crop)

label, confidence = recognizer.predict(crop)
name_guess = names[label] if 0 <= label < len(names) else "???"
print(f"\n=== RESULT ===")
print(f"Best match : {name_guess} (label {label})")
print(f"Confidence : {confidence:.1f}  (lower = better)")
print(f"Threshold  : {_LBPH_THRESHOLD}")
if confidence <= _LBPH_THRESHOLD:
    print(f"VERDICT    : RECOGNIZED ✓")
else:
    print(f"VERDICT    : UNKNOWN ✗  (confidence {confidence:.1f} > threshold {_LBPH_THRESHOLD})")
    print(f"            → raise threshold to at least {int(confidence)+5}")
