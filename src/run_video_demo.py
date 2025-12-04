#!/usr/bin/env python3
"""
Run video demo: runs YOLOv8 inference on an input video, writes an annotated video,
and creates a JSON report with frame-by-frame detections and an approximate unique pothole count.

Usage:
  python src/run_video_demo.py --video datasets/samples/video_demo.mp4 --weights runs/detect/train2/weights/best.pt

Outputs:
  - outputs/demo_video_out.mp4         (annotated video)
  - outputs/demo_report.json           (JSON report with per-frame detections + summary)
"""

import os
import json
import argparse
import cv2
import math
from ultralytics import YOLO
from collections import defaultdict

def iou(boxA, boxB):
    # boxes are (xmin, ymin, xmax, ymax)
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    if interArea == 0:
        return 0.0
    boxAArea = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

class SimpleTracker:
    """
    Very simple tracker for approximate unique-object counting across frames.
    Keeps centroids + bbox for each tracked object and matches by IoU threshold.
    """
    def __init__(self, iou_thresh=0.2):
        self.next_id = 1
        self.tracks = {}  # id -> {'bbox':(xmin,ymin,xmax,ymax), 'last_seen':frame_idx}
        self.iou_thresh = iou_thresh

    def update(self, detections, frame_idx):
        # detections: list of (xmin,ymin,xmax,ymax,conf)
        assigned = {}
        for det in detections:
            best_id = None
            best_iou = 0.0
            for tid, t in self.tracks.items():
                i = iou(det[:4], t['bbox'])
                if i > best_iou:
                    best_iou = i
                    best_id = tid
            if best_iou >= self.iou_thresh and best_id is not None:
                # update track
                self.tracks[best_id]['bbox'] = det[:4]
                self.tracks[best_id]['last_seen'] = frame_idx
                assigned[best_id] = det
            else:
                # new track
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {'bbox': det[:4], 'last_seen': frame_idx}
                assigned[tid] = det
        # optionally: remove stale tracks (not required, but keeps dict small)
        stale = []
        for tid, t in self.tracks.items():
            if frame_idx - t['last_seen'] > 300:  # if not seen for 300 frames, drop
                stale.append(tid)
        for tid in stale:
            del self.tracks[tid]
        return assigned  # mapping track_id -> det

def run_demo(video_path, weights_path, conf=0.25, imgsz=640, stride=3, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    out_video = os.path.join(out_dir, "demo_video_out.mp4")
    out_json = os.path.join(out_dir, "demo_report.json")

    # load model
    model = YOLO(weights_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_video, fourcc, fps/stride if stride>0 else fps, (width, height))

    frame_idx = 0
    results_report = {"frames": [], "summary": {}}
    tracker = SimpleTracker(iou_thresh=0.2)

    total_detections = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if stride > 1 and (frame_idx % stride != 0):
            continue

        # run inference on this frame
        res = model(frame, imgsz=imgsz, conf=conf)[0]

        dets = []
        for box in res.boxes:
            # box.xyxy -> tensor, convert to list
            xyxy = box.xyxy.cpu().numpy().tolist()[0] if hasattr(box.xyxy, 'cpu') else box.xyxy.tolist()[0]
            # but ultralytics may store boxes differently; fallback:
            try:
                xmin, ymin, xmax, ymax = [float(x) for x in xyxy]
            except:
                coords = list(map(float, box.xyxy[0].tolist()))
                xmin, ymin, xmax, ymax = coords
            conf_score = float(box.conf[0]) if hasattr(box.conf, 'cpu') else float(box.conf)
            cls = int(box.cls[0]) if hasattr(box.cls, 'cpu') else int(box.cls)
            # only class 0 (pothole) expected; keep all anyway
            dets.append((xmin, ymin, xmax, ymax, conf_score, cls))

        # track approximate unique IDs
        assigned = tracker.update([ (int(d[0]), int(d[1]), int(d[2]), int(d[3]), d[4]) for d in dets ], frame_idx)
        # assigned: track_id -> det

        # draw boxes + ids
        out_frame = frame.copy()
        frame_dets = []
        for tid, det in assigned.items():
            xmin, ymin, xmax, ymax, conf = det
            # find matching det to get cls (search dets)
            cls = 0
            for d in dets:
                if abs(d[0]-xmin) < 2 and abs(d[1]-ymin) < 2:
                    cls = d[5]
                    break
            label = f"ID{tid} {conf:.2f}"
            cv2.rectangle(out_frame, (xmin, ymin), (xmax, ymax), (0,255,0), 2)
            cv2.putText(out_frame, label, (xmin, max(15, ymin-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            frame_dets.append({
                "track_id": int(tid),
                "bbox": [int(xmin), int(ymin), int(xmax), int(ymax)],
                "conf": float(conf),
                "cls": int(cls)
            })

        total_detections += len(frame_dets)
        results_report["frames"].append({
            "frame_idx": frame_idx,
            "timestamp_s": frame_idx / fps,
            "num_detections": len(frame_dets),
            "detections": frame_dets
        })

        # write annotated frame to video
        writer.write(out_frame)

    # finalize
    cap.release()
    writer.release()

    # summary: approximate unique objects = track count
    approx_unique = len(tracker.tracks)
    results_report["summary"] = {
        "total_frames_processed": frame_idx // (stride if stride>0 else 1),
        "total_detections_accumulated": total_detections,
        "approx_unique_potholes_tracked": approx_unique,
        "video_path": video_path,
        "weights": weights_path
    }

    with open(out_json, "w") as f:
        json.dump(results_report, f, indent=2)

    return out_video, out_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--weights", required=True, help="Path to trained weights (.pt)")
    parser.add_argument("--conf", default=0.25, type=float, help="Confidence threshold")
    parser.add_argument("--imgsz", default=640, type=int, help="Image size for inference")
    parser.add_argument("--stride", default=3, type=int, help="Process every Nth frame (stride)")
    parser.add_argument("--out", default="outputs", help="Output directory")
    args = parser.parse_args()
    out_v, out_j = run_demo(args.video, args.weights, conf=args.conf, imgsz=args.imgsz, stride=args.stride, out_dir=args.out)
    print("Wrote annotated video:", out_v)
    print("Wrote JSON report:", out_j)
