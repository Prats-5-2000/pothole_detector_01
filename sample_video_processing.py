#!/usr/bin/env python3
"""
Sample Video Processing Script

This shows how the video processing pipeline works.
Requires: pip install opencv-python scikit-image
"""

import cv2
import numpy as np
from pathlib import Path
from skimage import measure

def extract_sample_frames():
    """Extract a few sample frames from one video"""
    print("🎬 Extracting sample frames...")

    # Example video path
    video_path = Path("datasets/Video_dataset/val/rgb/0081.mp4")

    if not video_path.exists():
        print("Sample video not found. Using first available video...")
        videos = list(Path("datasets/Video_dataset").glob("**/*.mp4"))
        if videos:
            video_path = videos[0]
        else:
            print("No videos found!")
            return

    print(f"Processing: {video_path}")

    # Open video
    cap = cv2.VideoCapture(str(video_path))

    # Get video info
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {fps} FPS, {frame_count} frames")

    # Extract every 30th frame (2 FPS)
    frame_interval = 30
    extracted = 0

    # Create output directory
    output_dir = Path("sample_frames")
    output_dir.mkdir(exist_ok=True)

    frame_num = 0
    while extracted < 5:  # Extract 5 frames
        ret, frame = cap.read()
        if not ret:
            break

        if frame_num % frame_interval == 0:
            frame_path = output_dir / "06d"
            cv2.imwrite(str(frame_path), frame)
            extracted += 1
            print(f"Extracted frame {frame_num} -> {frame_path}")

        frame_num += 1

    cap.release()
    print(f"✅ Extracted {extracted} sample frames to {output_dir}/")

def sample_mask_processing():
    """Show how mask processing works"""
    print("\n🎭 Sample mask processing...")

    # This would normally process a mask frame
    print("Mask processing requires scikit-image for connected components")
    print("Example: Find potholes in binary mask using connected component analysis")

if __name__ == "__main__":
    extract_sample_frames()
    sample_mask_processing()
