import os
import re

camera_file = "camera.py"
with open(camera_file, "r", encoding="utf-8") as f:
    code = f.read()

# 1. Update Threshold
code = code.replace("_LBPH_THRESHOLD = 170.0", "_LBPH_THRESHOLD = 140.0")

# 2. Add student_info helpers after _PROFILES_DIR
student_info_code = """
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
"""
code = code.replace('_PROFILES_DIR = os.path.join(os.path.dirname(__file__), "static", "profiles")', 
                   '_PROFILES_DIR = os.path.join(os.path.dirname(__file__), "static", "profiles")\n' + student_info_code)

# 3. Rewrite _load_known_faces
load_known_faces_original = """def _load_known_faces() -> tuple[list[str], list[str], "cv2.face.LBPHFaceRecognizer", bool]:"""
load_known_faces_new = """def _load_known_faces() -> tuple[list[str], list[str], "cv2.face.LBPHFaceRecognizer", bool]:
    names:  list[str] = []
    prns:   list[str] = []
    faces:  list      = []
    labels: list[int] = []
    identity_map = {}

    os.makedirs(_PROFILES_DIR, exist_ok=True)
    supported = {".jpg", ".jpeg", ".png"}

    for fname in sorted(os.listdir(_PROFILES_DIR)):
        if fname == "student_info.json": continue
        ext = os.path.splitext(fname)[1].lower()
        if ext not in supported:
            continue

        stem  = os.path.splitext(fname)[0]
        parts = stem.split("_")
        
        if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
            name = "_".join(parts[:-2]).strip()
            prn  = parts[-2].strip()
        elif len(parts) >= 2:
            name = "_".join(parts[:-1]).strip()
            prn  = parts[-1].strip()
        else:
            print(f"[enroll] Skipping '{fname}' – expected Name_PRN format.")
            continue

        img_path = os.path.join(_PROFILES_DIR, fname)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[enroll] Cannot read '{fname}' – skipping.")
            continue

        ih, iw = img.shape
        scale = 1.0
        if iw > 800:
            scale = 800.0 / iw
            small_img = cv2.resize(img, (int(iw * scale), int(ih * scale)))
        else:
            small_img = img

        detected = _face_cascade.detectMultiScale(small_img, 1.05, 3, minSize=(30, 30))
        if len(detected) > 0:
            x, y, w, h = detected[0]
            x, y, w, h = int(x / scale), int(y / scale), int(w / scale), int(h / scale)
            face_crop = img[y:y+h, x:x+w]
        else:
            print(f"[enroll] No Haar face in '{fname}'; using full-image crop.")
            face_crop = img

        face_crop = cv2.resize(face_crop, (200, 200))
        face_crop = _CLAHE.apply(face_crop)

        key = (name.lower(), prn)
        if key not in identity_map:
            label = len(names)
            identity_map[key] = label
            names.append(name.title().replace('-', ' '))
            prns.append(prn)
        else:
            label = identity_map[key]

        variants = _augment_face(face_crop)
        faces.extend(variants)
        labels.extend([label] * len(variants))

        print(f"[enroll] {name.title().replace('-', ' ')} (PRN {prn}) – label {label}, {len(variants)} samples from '{fname}'")

    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=2, neighbors=16, grid_x=8, grid_y=8)
    trained = len(faces) > 0
    if trained:
        recognizer.train(faces, np.array(labels, dtype=np.int32))
        print(f"[enroll] LBPH trained: {len(names)} student(s), {len(faces)} total samples.")
    else:
        print("[enroll] WARNING: No profiles found – recognition disabled.")

    return names, prns, recognizer, trained

def _dummy_for_regex"""

# Replace the whole _load_known_faces function by using regex
code = re.sub(r'def _load_known_faces\(\) -> tuple\[list\[str\], list\[str\], "cv2\.face\.LBPHFaceRecognizer", bool\]:.*?def _init_phone_detector', 
              load_known_faces_new + '():\n    """Load YOLOv8-nano', code, flags=re.DOTALL)

code = code.replace("def _dummy_for_regex():\n    \"\"\"Load YOLOv8-nano", "def _init_phone_detector():\n    \"\"\"Load YOLOv8-nano")


# 4. Add _latest_clean_frame
code = code.replace("self._latest_jpg: bytes | None = None", "self._latest_jpg: bytes | None = None\n        self._latest_clean_frame = None")

# 5. Add process_frame clean copy
process_frame_target = """        # Mirror so the feed feels natural (external cameras are not mirrored)
        frame  = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]          # high-res dimensions (e.g. 1920×1080)

        now = time.time()"""

process_frame_new = """        # Mirror so the feed feels natural (external cameras are not mirrored)
        frame  = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]          # high-res dimensions (e.g. 1920×1080)
        
        with self._frame_lock:
            self._latest_clean_frame = frame.copy()

        now = time.time()"""
code = code.replace(process_frame_target, process_frame_new)

# 6. Add retrain and capture_enrollment_frame methods before release()
methods = """
    def retrain(self) -> dict:
        (self._known_names,
         self._known_prns,
         self._recognizer,
         self._recog_ready) = _load_known_faces()
        return {"students": len(self._known_names)}

    def capture_enrollment_frame(self) -> str | None:
        with self._frame_lock:
            clean_frame = self._latest_clean_frame
        
        if clean_frame is None:
            return None
        
        import base64
        _, jpg = cv2.imencode(".jpg", clean_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(jpg.tobytes()).decode("ascii")

    def release(self) -> None:"""
code = code.replace("    def release(self) -> None:", methods)

with open(camera_file, "w", encoding="utf-8") as f:
    f.write(code)
