#!/usr/bin/env python3
import os
import cv2
from ultralytics import YOLO
from pathlib import Path

def run_demo():
    print("Running demo on validation frames...")

    model_path = "runs/detect/video_merged/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return

    # Load model
    model = YOLO(model_path)

    # Create output directory
    output_dir = Path("outputs/video_dataset_demo")
    output_dir.mkdir(exist_ok=True)

    # Process a few validation frames
    val_frames_dir = Path("datasets/Video_dataset/val/rgb_frames")
    if not val_frames_dir.exists():
        print("Validation frames not found")
        return

    frame_files = list(val_frames_dir.glob("*.jpg"))[:10]  # Process first 10 frames

    for frame_path in frame_files:
        print(f"Processing {frame_path.name}...")

        # Run inference
        results = model(frame_path, conf=0.3, verbose=False)

        # Save annotated image
        if results and len(results) > 0:
            result = results[0]
            annotated = result.plot()
            output_path = output_dir / f"detected_{frame_path.name}"
            cv2.imwrite(str(output_path), annotated)

    print(f"Demo complete. Check results in: {output_dir}")

if __name__ == "__main__":
    run_demo()
