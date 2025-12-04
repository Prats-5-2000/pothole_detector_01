#!/usr/bin/env python3
"""
Simplified Video Dataset Processor

This version works with basic Python and provides clear instructions
for setting up the full processing pipeline.
"""

import os
import json
from pathlib import Path


def scan_video_dataset():
    """Scan and report on the video dataset structure"""
    print("🔍 Scanning Video_dataset structure...")

    video_dataset_path = Path("datasets/Video_dataset")

    if not video_dataset_path.exists():
        print("❌ datasets/Video_dataset/ not found!")
        return None

    structure = {}

    for split in ['train', 'val', 'test']:
        split_path = video_dataset_path / split
        if not split_path.exists():
            print(f"⚠️  {split}/ not found")
            continue

        rgb_path = split_path / "rgb"
        mask_path = split_path / "mask"

        rgb_videos = list(rgb_path.glob("*.mp4")) if rgb_path.exists() else []
        mask_videos = list(mask_path.glob("*.mp4")) if mask_path.exists() else []

        structure[split] = {
            'rgb_count': len(rgb_videos),
            'mask_count': len(mask_videos),
            'rgb_path': str(rgb_path),
            'mask_path': str(mask_path)
        }

        print(f"📊 {split}: {len(rgb_videos)} RGB videos, {len(mask_videos)} mask videos")

    return structure


def generate_processing_instructions(structure):
    """Generate instructions for processing the dataset"""
    print("\n🔧 PROCESSING INSTRUCTIONS:")
    print("=" * 50)

    total_rgb = sum(info['rgb_count'] for info in structure.values())
    total_mask = sum(info['mask_count'] for info in structure.values())

    print("1. Install Dependencies:")
    print("   pip3 install opencv-python scikit-image ultralytics tqdm")
    print()
    print("2. Run Frame Extraction:")
    print("   python3 src/video_dataset_processor.py --run-pipeline")
    print()
    print("3. Expected Output Structure:")
    print("   datasets/Video_dataset/")
    print("   ├── train/")
    print("   │   ├── rgb_frames/          # JPG frames")
    print("   │   ├── mask_frames/         # PNG frames")
    print("   │   └── labels_yolo/         # TXT annotations")
    print("   ├── val/")
    print("   │   └── ... (same structure)")
    print("   └── test/")
    print("       └── ... (same structure)")
    print()
    print("4. Integration Results:")
    print("   datasets/merged_video/       # Combined dataset")
    print("   configs/dataset_video.yaml   # Dataset config")
    print("   runs/detect/video_merged/    # Training results")
    print("   outputs/video_dataset_demo/  # Demo results")
    print()

    return {
        'total_rgb_videos': total_rgb,
        'total_mask_videos': total_mask,
        'structure': structure
    }


def create_sample_processing_script():
    """Create a sample script showing how processing works"""
    sample_script = '''#!/usr/bin/env python3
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
    print("\\n🎭 Sample mask processing...")

    # This would normally process a mask frame
    print("Mask processing requires scikit-image for connected components")
    print("Example: Find potholes in binary mask using connected component analysis")

if __name__ == "__main__":
    extract_sample_frames()
    sample_mask_processing()
'''

    script_path = Path("sample_video_processing.py")
    with open(script_path, 'w') as f:
        f.write(sample_script)

    print(f"✅ Created sample script: {script_path}")
    return script_path


def main():
    print("🎬 VIDEO DATASET PROCESSOR - SIMPLIFIED VERSION")
    print("=" * 60)

    # Scan dataset
    structure = scan_video_dataset()

    if not structure:
        print("❌ Dataset scan failed. Please check datasets/Video_dataset/")
        return

    # Generate instructions
    stats = generate_processing_instructions(structure)

    # Save scan results
    results_file = Path("video_dataset_scan.json")
    with open(results_file, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"✅ Scan results saved to: {results_file}")

    # Create sample script
    sample_script = create_sample_processing_script()

    print("\\n🚀 NEXT STEPS:")
    print("1. Install dependencies: pip3 install opencv-python scikit-image ultralytics tqdm")
    print("2. Run sample processing: python3 sample_video_processing.py")
    print("3. Run full pipeline: python3 src/video_dataset_processor.py --run-pipeline")
    print("4. Train model: python3 src/train_video_model.py")
    print("5. Run demo: python3 src/demo_video_dataset.py")


if __name__ == "__main__":
    main()
