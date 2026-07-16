# -*- coding: utf-8 -*-
"""
phone_detection.py  --  Modular Mobile Phone Detector (Phase 2.0)
================================================================
Encapsulates YOLOv8 phone detection and custom warning rendering.
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO

class PhoneDetector:
    """Detects mobile phones (COCO class 67) in real time using YOLOv8-nano."""

    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.60):
        """Initialize the YOLOv8 phone detector.
        
        Args:
            model_path (str): Path to the YOLOv8 model weights file.
            conf_threshold (float): Default confidence threshold for visual warnings.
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
        
        # Warm up: run a dummy inference pass to avoid latency on the first real frame
        self.model.predict(
            source=np.zeros((64, 64, 3), dtype=np.uint8),
            classes=[67], # COCO label 67 is cell phone
            conf=0.1,
            verbose=False
        )
        print("[phone] YOLOv8 warm-up inference completed successfully.")

    def detect(self, frame, conf=None):
        """Run YOLO phone detection on the frame.
        
        Args:
            frame (np.ndarray): The input frame (BGR).
            conf (float, optional): Custom confidence threshold override.
            
        Returns:
            list[dict]: List of detections, each with:
                - "box": (x1, y1, x2, y2) bounding box in input frame coordinates.
                - "conf": float confidence score between 0.0 and 1.0.
        """
        threshold = conf if conf is not None else self.conf_threshold
        results = self.model.predict(
            source=frame,
            classes=[67],  # COCO class 67 is cell phone
            conf=threshold,
            verbose=False
        )
        
        detections = []
        for r in results:
            for box in r.boxes:
                # Convert xyxy tensor to list
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                score = float(box.conf[0])
                detections.append({
                    "box": (int(x1), int(y1), int(x2), int(y2)),
                    "conf": score
                })
        return detections

    def draw_warnings(self, frame, detections, scale_x=1.0, scale_y=1.0):
        """Draw red bounding boxes and premium warning labels above detected phones.
        
        Args:
            frame (np.ndarray): BGR image to draw overlays on (usually high-res).
            detections (list[dict]): Detections returned by detect().
            scale_x (float): Scale factor for X coordinates (if detect ran on a resized image).
            scale_y (float): Scale factor for Y coordinates (if detect ran on a resized image).
        """
        for det in detections:
            conf = det["conf"]
            # Enforce the requirement: show visual warnings only if confidence > 0.60
            if conf <= 0.60:
                continue

            x1, y1, x2, y2 = det["box"]
            
            # Translate coordinates back to target frame space
            px1 = int(x1 * scale_x)
            py1 = int(y1 * scale_y)
            px2 = int(x2 * scale_x)
            py2 = int(y2 * scale_y)
            
            # 1. Draw a bright red bounding box around the phone
            cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 0, 255), 2)
            
            # 2. Draw a premium warning badge "⚠️ Mobile Phone Detected" above the box
            self._draw_warning_badge(frame, "Mobile Phone Detected", px1, py1, px2, py2)

    def _draw_warning_badge(self, frame, text, x1, y1, x2, y2):
        """Draw a custom semi-transparent warning badge with a warning triangle icon.
        
        Avoids standard cv2.putText Unicode replacement characters (e.g. '?') by
        rendering a clean vector warning triangle icon and the label text.
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness = 1
        
        # Calculate text size
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        
        # Warning icon (triangle) size
        pad = 6
        tri_w = 14
        tri_h = 12
        
        badge_w = tri_w + pad + text_w + pad * 2
        badge_h = max(tri_h, text_h) + pad * 2
        
        bx1 = x1
        by1 = y1 - badge_h
        bx2 = x1 + badge_w
        by2 = y1
        
        # Bounds checks: prevent the badge from clipping out of the screen
        fh, fw = frame.shape[:2]
        if by1 < 0:
            # If clipping top, place the warning badge inside or below the box
            by1 = y2 + 2
            by2 = by1 + badge_h
            
        if bx2 > fw:
            bx2 = fw - 5
            bx1 = max(0, bx2 - badge_w)
            
        # Draw semi-transparent background (dark red)
        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 0, 139), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # Draw bright red border
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 0, 255), 1)
        
        # Draw warning triangle icon (Yellow / Gold)
        tx = bx1 + pad
        ty = by1 + (badge_h - tri_h) // 2
        pt1 = (tx + tri_w // 2, ty)
        pt2 = (tx, ty + tri_h)
        pt3 = (tx + tri_w, ty + tri_h)
        cv2.drawContours(frame, [np.array([pt1, pt2, pt3], dtype=np.int32)], 0, (0, 215, 255), -1)
        
        # Draw the exclamation mark (!) inside the warning triangle
        cv2.line(frame, (tx + tri_w // 2, ty + 3), (tx + tri_w // 2, ty + 7), (0, 0, 0), 1)
        cv2.circle(frame, (tx + tri_w // 2, ty + 10), 1, (0, 0, 0), -1)
        
        # Draw warning text "Mobile Phone Detected" next to the warning icon
        text_x = tx + tri_w + pad
        text_y = by1 + pad + text_h + (badge_h - pad * 2 - text_h) // 2
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
