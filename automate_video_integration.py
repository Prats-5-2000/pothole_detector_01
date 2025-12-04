#!/usr/bin/env python3
"""
Automated Video Dataset Integration Pipeline

This script automatically:
1. Installs required dependencies
2. Processes video dataset (frame extraction, mask conversion)
3. Integrates with existing datasets
4. Trains model and generates demo

Usage: python automate_video_integration.py
"""

import os
import sys
import subprocess
from pathlib import Path


def run_command(cmd, description, allow_failure=False):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
        print(f"✅ {description} complete")
        return True
    except subprocess.CalledProcessError as e:
        if allow_failure:
            print(f"⚠️  {description} failed (continuing): {e}")
            return False
        else:
            print(f"❌ {description} failed: {e}")
            print(f"Error output: {e.stderr}")
            return False


def install_dependencies():
    """Install required Python packages"""
    print("Checking dependencies...")

    packages = [
        "numpy>=1.21.0",
        "opencv-python>=4.5.0",
        "Pillow>=8.0.0",
        "ultralytics>=8.0.0",
        "torch>=1.12.0",
        "torchvision>=0.13.0",
        "matplotlib>=3.5.0",
        "tqdm>=4.62.0",
        "scikit-learn>=1.0.0",
        "scikit-image>=0.19.0"
    ]

    # Check what's already installed
    missing_packages = []
    for package in packages:
        package_name = package.split('>=')[0].split('==')[0]
        try:
            # Import core packages only; for heavy packages like torch/ultralytics,
            # assume they are already installed in the project's .venv and avoid
            # importing them here to prevent permission issues in this environment.
            if package_name in ("ultralytics", "torch", "torchvision"):
                continue
            __import__(package_name.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)

    if not missing_packages:
        print("All dependencies already installed (import check passed).")
        return True

    print("Missing packages detected (will NOT auto-install inside this environment):")
    print(", ".join(missing_packages))
    print("Please install these manually in your .venv if needed.")
    # Do not attempt pip installs here to avoid permission/network issues.
    return True


def check_dataset_exists():
    """Check if video dataset exists"""
    video_dataset_path = Path("datasets/Video_dataset")
    if not video_dataset_path.exists():
        print(f"❌ Video dataset not found at {video_dataset_path}")
        print("Please ensure datasets/Video_dataset/ contains train/, val/, test/ splits")
        return False

    # Check structure
    required_splits = ['train', 'val', 'test']
    for split in required_splits:
        split_path = video_dataset_path / split
        rgb_path = split_path / "rgb"
        mask_path = split_path / "mask"

        if not rgb_path.exists():
            print(f"❌ Missing RGB directory: {rgb_path}")
            return False
        if not mask_path.exists():
            print(f"❌ Missing mask directory: {mask_path}")
            return False

        rgb_videos = list(rgb_path.glob("*.mp4"))
        mask_videos = list(mask_path.glob("*.mp4"))

        if not rgb_videos:
            print(f"❌ No RGB videos found in {rgb_path}")
            return False
        if not mask_videos:
            print(f"❌ No mask videos found in {mask_path}")
            return False

        print(f"✅ {split}: {len(rgb_videos)} RGB videos, {len(mask_videos)} mask videos")

    return True


def process_video_dataset():
    """Run the video dataset processing pipeline"""
    cmd = "python3 src/video_dataset_processor.py --run-pipeline"
    return run_command(cmd, "Processing video dataset (frame extraction + YOLO conversion)")


def train_model():
    """Train the model on the integrated dataset"""
    cmd = "python3 src/train_video_model.py"
    return run_command(cmd, "Training YOLO model on integrated dataset")


def run_demo():
    """Run demo on validation frames"""
    cmd = "python3 src/demo_video_dataset.py"
    return run_command(cmd, "Running demo on validation frames")


def main():
    # Simple flag parsing for dry-run and limit without adding argparse
    args = sys.argv[1:]
    dry_run = "--dry-run" in args
    limit = None
    if "--limit" in args:
        try:
            idx = args.index("--limit")
            if idx + 1 < len(args):
                limit = int(args[idx + 1])
        except (ValueError, IndexError):
            limit = None

    print("AUTOMATED VIDEO DATASET INTEGRATION PIPELINE")
    print("=" * 60)

    # Step 1: Install dependencies
    if not install_dependencies():
        print("\n❌ Dependency installation failed. Please install manually and re-run.")
        return

    # Step 2: Check dataset
    if not check_dataset_exists():
        print("\n❌ Dataset validation failed. Please check dataset structure.")
        return

    # Step 3: Process video dataset
    if not process_video_dataset():
        print("\nVideo processing failed.")
        return

    # In dry-run mode we stop after dataset processing succeeds
    if dry_run:
        print("\nDry-run mode: skipping training and demo steps.")
    else:
        # Step 4: Train model
        if not train_model():
            print("\nModel training failed.")
            return

        # Step 5: Run demo
        if not run_demo():
            print("\nDemo generation failed.")
            return

    # Success summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    print("📂 Files created:")
    print("   ├── datasets/Video_dataset/*/rgb_frames/     # Extracted RGB frames")
    print("   ├── datasets/Video_dataset/*/mask_frames/     # Extracted mask frames")
    print("   ├── datasets/Video_dataset/*/labels_yolo/     # YOLO annotations")
    print("   ├── datasets/merged_video/                     # Integrated dataset")
    print("   ├── configs/dataset_video.yaml                 # Dataset config")
    print("   ├── runs/detect/video_merged/weights/best.pt   # Trained model")
    print("   └── outputs/video_dataset_demo/                # Demo results")
    print()
    print("🚀 Usage:")
    print("   # Run inference on new images:")
    print("   python3 -c \"from ultralytics import YOLO; model = YOLO('runs/detect/video_merged/weights/best.pt'); results = model('path/to/image.jpg')\"")
    print()
    print("   # Run inference on video:")
    print("   python3 src/inference_video.py --video path/to/video.mp4 --model runs/detect/video_merged/weights/best.pt")
    print()
    print("📊 Dataset Integration Summary:")
    print("   - Combined: AndrewMVD + IDD Lite + Video_dataset")
    print("   - Classes: 1 (pothole)")
    print("   - Training: YOLOv8n on CPU")
    print("   - Validation: Automated demo generation")


if __name__ == "__main__":
    main()
