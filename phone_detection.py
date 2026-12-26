# -*- coding: utf-8 -*-
"""
phone_detection.py  --  Modular Mobile Phone Detector (Phase 2.0)
================================================================
Encapsulates YOLOv8 phone detection and custom warning rendering.
"""

import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# COCO class ids
_PERSON = 0
_PHONE  = 67

_PERSON_CONF = 0.35

class PhoneDetector:
    """Detects mobile phones (COCO class 67) in real time using YOLOv8-nano."""

    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.30):
        """Initialize the YOLOv8 phone detector.
        
        Args:
            model_path (str): Path to the YOLOv8 model weights file.
            conf_threshold (float): Default confidence needed to report a phone.
        """
        # Ensure model path is absolute relative to this file's directory if file exists
        if not os.path.isabs(model_path):
            dir_name = os.path.dirname(os.path.abspath(__file__))
            candidate = os.path.join(dir_name, model_path)
            if os.path.exists(candidate):
                model_path = candidate

        self.model_path = model_path
        self.conf_threshold = conf_threshold
        
        print(f"[phone] Initializing YOLOv8 detector with model: {self.model_path}")
        self.model = YOLO(self.model_path)
        self.device = ("mps" if torch.backends.mps.is_available()
                       else 0 if torch.cuda.is_available() else "cpu")
        
        # Warm up: run a dummy inference pass to avoid latency on the first real frame
        self.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
        print("[phone] YOLOv8 warm-up inference completed successfully.")

    def detect(self, frame):
        """Find phones and people in a full-resolution BGR frame.

        The frame must keep its real shape: squashing it, or running at a
        smaller size, makes hand-held phones too small and thin to recognise.

        Returns:
            (phones, people): phones is a list of {"box": (x1, y1, x2, y2), "conf": float}
            in frame coordinates; people is the number of people in view.
        """
        phones = []
        for box in self._predict(frame, _PHONE, self.conf_threshold, imgsz=1280):
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            phones.append({"box": (x1, y1, x2, y2), "conf": float(box.conf[0])})

        # Someone close to the camera is recognised better at the smaller size.
        people = len(self._predict(frame, _PERSON, _PERSON_CONF, imgsz=640))
        return phones, people

    def _predict(self, frame, class_id, conf, imgsz):
        return self.model.predict(source=frame, imgsz=imgsz, classes=[class_id],
                                  conf=conf, device=self.device, verbose=False)[0].boxes

    def draw_warnings(self, frame, detections):
        """Draw a thin red box and a small label on each phone found by detect()."""
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            top = max(0, y1 - 20)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 50, 200), 2)
            cv2.rectangle(frame, (x1 - 1, top), (x1 + 54, top + 20), (60, 50, 200), -1)
            cv2.putText(frame, "Phone", (x1 + 5, top + 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1, cv2.LINE_AA)
