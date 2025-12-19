#!/usr/bin/env python3
"""
People counter using YOLOv8 (person class) + built-in ByteTrack tracking.
Counts entries/exits across a virtual line (default horizontal mid-line) and can
optionally output annotated video.
"""

import os
import cv2
import time
import math
import uuid
from typing import Dict, List, Tuple, Optional

import numpy as np
from ultralytics import YOLO


def point_line_side(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    # Positive if on one side, negative on the other, zero on line.
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


class PeopleCounter:
    def __init__(self, model_name: str = "yolov8n.pt", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self.model: Optional[YOLO] = None

    def load_model(self):
        if self.model is None:
            self.model = YOLO(self.model_name)
            if self.device:
                self.model.to(self.device)
        return self.model

    def process_video(
        self,
        input_path: str,
        out_dir: str,
        confidence_threshold: float = 0.35,
        line: Optional[List[Tuple[int, int]]] = None,
        frame_stride: int = 1,
        return_annotated: bool = True,
    ) -> Dict:
        """
        Process a video to count people crossing a line.
        Returns analytics dict and optional annotated video path.
        """
        model = self.load_model()
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError("Failed to open video")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)

        if line is None:
            line = [(0, height // 2), (width, height // 2)]

        writer = None
        annotated_path = None
        if return_annotated:
            os.makedirs(out_dir, exist_ok=True)
            annotated_path = os.path.join(out_dir, f"{uuid.uuid4()}_people.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(annotated_path, fourcc, fps, (width, height))

        track_last_side: Dict[int, float] = {}
        occupancy = 0
        total_in = 0
        total_out = 0
        events: List[Dict] = []

        frame_idx = 0
        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_stride > 1 and (frame_idx % frame_stride != 0):
                if writer is not None:
                    writer.write(frame)
                continue

            # Run detection + tracking
            results = model.track(
                source=frame,
                persist=True,
                verbose=False,
                conf=confidence_threshold,
                classes=[0],  # person
                tracker="bytetrack.yaml",
            )
            if not results or len(results) == 0:
                if writer is not None:
                    writer.write(frame)
                continue

            boxes = results[0].boxes
            ids = boxes.id
            xyxy = boxes.xyxy
            confs = boxes.conf

            if ids is None or xyxy is None:
                if writer is not None:
                    writer.write(frame)
                continue

            for i in range(len(ids)):
                track_id = int(ids[i])
                x1, y1, x2, y2 = xyxy[i].tolist()
                conf = float(confs[i])

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                side = point_line_side((cx, cy), line[0], line[1])

                last_side = track_last_side.get(track_id)
                if last_side is not None:
                    # Crossing detected when sign changes
                    if last_side <= 0 < side:
                        total_in += 1
                        occupancy += 1
                        events.append(
                            {"track_id": track_id, "event": "in", "frame": frame_idx, "confidence": conf}
                        )
                    elif last_side >= 0 > side:
                        total_out += 1
                        occupancy = max(0, occupancy - 1)
                        events.append(
                            {"track_id": track_id, "event": "out", "frame": frame_idx, "confidence": conf}
                        )
                track_last_side[track_id] = side

                if writer is not None:
                    color = (0, 255, 0) if side >= 0 else (0, 165, 255)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.putText(
                        frame,
                        f"ID {track_id}",
                        (int(x1), int(y1) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

            if writer is not None:
                # Draw counting line
                cv2.line(frame, line[0], line[1], (255, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"In:{total_in} Out:{total_out} Occ:{occupancy}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                writer.write(frame)

        cap.release()
        if writer is not None:
            writer.release()

        elapsed = time.time() - start_time
        analytics = {
            "total_in": total_in,
            "total_out": total_out,
            "current_occupancy": occupancy,
            "events": events,
            "fps": (frame_idx / elapsed) if elapsed > 0 else 0.0,
            "processed_frames": frame_idx,
            "frame_stride": frame_stride,
            "line": line,
            "annotated_video_path": annotated_path,
        }
        return analytics

