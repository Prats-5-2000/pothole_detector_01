#!/usr/bin/env python3
"""
Video Dataset Processor for Pothole Detection

This script automatically processes the Video_dataset containing RGB and mask videos,
extracts frames, converts masks to YOLO annotations, and integrates with existing datasets.

Features:
- Frame extraction from videos at configurable FPS
- Mask-to-YOLO conversion using connected components
- Automatic dataset integration
- Comprehensive error handling and logging
"""

import os
import shutil
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
import yaml
import json
import subprocess
import sys


class VideoDatasetProcessor:
    def __init__(self, video_dataset_path="datasets/Video_dataset", fps=1):
        self.video_dataset_path = Path(video_dataset_path)
        self.fps = fps
        self.splits = ['train', 'val', 'test']

        # Check for required dependencies
        self.check_dependencies()

    def check_dependencies(self):
        """Check if required packages are available"""
        missing_packages = []

        try:
            import cv2
            self.cv2 = cv2
        except ImportError:
            missing_packages.append("opencv-python")

        try:
            from skimage import measure
            self.measure = measure
        except ImportError:
            missing_packages.append("scikit-image")

        if missing_packages:
            # Keep this message ASCII-only to avoid encoding issues
            print("Missing required packages:", ", ".join(missing_packages))
            print("Please install with: pip install " + " ".join(missing_packages))
            sys.exit(1)

        print("All required video-processing dependencies found.")

    def scan_dataset_structure(self):
        """Scan and validate the video dataset structure"""
        print("Scanning Video_dataset structure...")

        if not self.video_dataset_path.exists():
            print(f"Video_dataset not found at {self.video_dataset_path}")
            return False

        structure_info = {}

        for split in self.splits:
            split_path = self.video_dataset_path / split
            if not split_path.exists():
                print(f"Warning: split '{split}' not found, skipping.")
                continue

            rgb_path = split_path / "rgb"
            mask_path = split_path / "mask"

            rgb_videos = list(rgb_path.glob("*.mp4")) if rgb_path.exists() else []
            mask_videos = list(mask_path.glob("*.mp4")) if mask_path.exists() else []

            structure_info[split] = {
                'rgb_videos': len(rgb_videos),
                'mask_videos': len(mask_videos),
                'rgb_path': rgb_path,
                'mask_path': mask_path,
                'rgb_sample': rgb_videos[:3] if rgb_videos else [],
                'mask_sample': mask_videos[:3] if mask_videos else []
            }

            print(
                f"{split.upper()}: {len(rgb_videos)} RGB videos, "
                f"{len(mask_videos)} mask videos"
            )

            # Check matching
            if len(rgb_videos) != len(mask_videos):
                print(
                    f"Warning: mismatch in {split}: "
                    f"RGB ({len(rgb_videos)}) vs Mask ({len(mask_videos)})"
                )

        return structure_info

    def extract_frames_opencv(self, video_path, output_dir, prefix, fps=None):
        """Extract frames using OpenCV"""
        if fps is None:
            fps = self.fps

        cap = self.cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Could not open video: {video_path}")
            return 0

        video_fps = cap.get(self.cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(self.cv2.CAP_PROP_FRAME_COUNT))

        # Calculate frame interval (every Nth frame for target FPS)
        frame_interval = max(1, int(video_fps / fps))

        print(
            f"Processing {video_path.name}: {total_frames} frames at "
            f"{video_fps:.2f} FPS"
        )
        print(f"   Extracting every {frame_interval}th frame (target {fps} FPS)")

        frame_count = 0
        extracted_count = 0
        saved_index = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Extract frame at target intervals
            if frame_count % frame_interval == 0:
                saved_index += 1
                frame_filename = f"{prefix}_frame_{saved_index:06d}.jpg"
                frame_path = output_dir / frame_filename

                success = self.cv2.imwrite(str(frame_path), frame)
                if success:
                    extracted_count += 1
                else:
                    print(f"Warning: failed to save frame {frame_count}")

            frame_count += 1

        cap.release()
        print(f"Extracted {extracted_count} frames to {output_dir}")
        return extracted_count

    def extract_frames_ffmpeg(self, video_path, output_dir, prefix, fps=None):
        """Extract frames using ffmpeg command line"""
        if fps is None:
            fps = self.fps

        output_pattern = str(output_dir / f"{prefix}_frame_%06d.jpg")

        cmd = [
            'ffmpeg', '-i', str(video_path),
            '-vf', f'fps={fps}',
            '-q:v', '2',  # High quality
            output_pattern
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            # Count extracted frames
            extracted_files = list(output_dir.glob(f"{prefix}_frame_*.jpg"))
#             print(f"✅ Extracted {len(extracted_files)} frames using ffmpeg")  # AUTO-FIX: commented non-ASCII content
            return len(extracted_files)
        except subprocess.CalledProcessError as e:
#             print(f"❌ ffmpeg extraction failed: {e}")  # AUTO-FIX: commented non-ASCII content
            return 0
        except FileNotFoundError:
#             print("❌ ffmpeg not available, falling back to OpenCV")  # AUTO-FIX: commented non-ASCII content
            return self.extract_frames_opencv(video_path, output_dir, prefix, fps)

    def extract_frames_from_videos(self, structure_info, use_ffmpeg=True):
        """Extract frames from all videos in the dataset"""
        print("Extracting frames from videos...")

        extraction_methods = {
            'rgb': self.extract_frames_ffmpeg if use_ffmpeg else self.extract_frames_opencv,
            'mask': self.extract_frames_ffmpeg if use_ffmpeg else self.extract_frames_opencv
        }

        for split, info in structure_info.items():
            print(f"\nProcessing split: {split}")

            # Create output directories
            rgb_frames_dir = self.video_dataset_path / split / "rgb_frames"
            mask_frames_dir = self.video_dataset_path / split / "mask_frames"
            rgb_frames_dir.mkdir(exist_ok=True)
            mask_frames_dir.mkdir(exist_ok=True)

            # Extract RGB frames
            rgb_videos = list(info['rgb_path'].glob("*.mp4"))
            for video_path in tqdm(rgb_videos, desc=f"RGB {split}"):
                prefix = video_path.stem
                extraction_methods['rgb'](video_path, rgb_frames_dir, prefix)

            # Extract mask frames
            mask_videos = list(info['mask_path'].glob("*.mp4"))
            for video_path in tqdm(mask_videos, desc=f"Mask {split}"):
                prefix = video_path.stem
                extraction_methods['mask'](video_path, mask_frames_dir, prefix)

            # Store frame directories in info
            info['rgb_frames_dir'] = rgb_frames_dir
            info['mask_frames_dir'] = mask_frames_dir

        return structure_info

    def resize_mask_to_match_rgb(self, mask_frame, rgb_frame):
        """Resize mask frame to match RGB frame dimensions"""
        mask_h, mask_w = mask_frame.shape[:2]
        rgb_h, rgb_w = rgb_frame.shape[:2]

        if (mask_h, mask_w) != (rgb_h, rgb_w):
            mask_frame = self.cv2.resize(mask_frame, (rgb_w, rgb_h), interpolation=self.cv2.INTER_NEAREST)

        return mask_frame

    def mask_to_yolo_annotations(self, mask_image, min_area=100):
        """Convert binary mask to YOLO bounding box annotations"""
        # Ensure mask is binary
        if len(mask_image.shape) > 2:
            mask_image = self.cv2.cvtColor(mask_image, self.cv2.COLOR_BGR2GRAY)

        # Threshold to binary
        _, binary_mask = self.cv2.threshold(mask_image, 127, 255, self.cv2.THRESH_BINARY)

        # Find connected components
        labels = self.measure.label(binary_mask)
        regions = self.measure.regionprops(labels)

        annotations = []
        h, w = binary_mask.shape

        for region in regions:
            # Skip small regions (noise)
            if region.area < min_area:
                continue

            # Get bounding box
            min_row, min_col, max_row, max_col = region.bbox

            # Convert to YOLO format
            x_center = (min_col + max_col) / 2 / w
            y_center = (min_row + max_row) / 2 / h
            bbox_width = (max_col - min_col) / w
            bbox_height = (max_row - min_row) / h

            # Class 0 = pothole
            annotations.append([0, x_center, y_center, bbox_width, bbox_height])

        return annotations

    def process_masks_to_yolo(self, structure_info):
        """Convert mask frames to YOLO annotations"""
        print("Converting mask frames to YOLO annotations...")

        for split, info in structure_info.items():
            print(f"\nProcessing masks for split: {split}")

            rgb_frames_dir = info['rgb_frames_dir']
            mask_frames_dir = info['mask_frames_dir']
            labels_dir = self.video_dataset_path / split / "labels_yolo"
            labels_dir.mkdir(exist_ok=True)

            # Get all RGB frames for this split
            rgb_frames = {}
            for rgb_frame_path in rgb_frames_dir.glob("*.jpg"):
                # Extract video name and frame number
                parts = rgb_frame_path.stem.split('_frame_')
                if len(parts) == 2:
                    video_name, frame_num = parts
                    key = f"{video_name}_{frame_num}"
                    rgb_frames[key] = rgb_frame_path

            total_annotations = 0
            processed_frames = 0

            # Process corresponding mask frames (support both PNG and JPG masks)
            mask_files = list(mask_frames_dir.glob("*.png")) + list(
                mask_frames_dir.glob("*.jpg")
            )
            mask_files = sorted(mask_files)

            for mask_frame_path in tqdm(mask_files, desc=f"YOLO {split}"):
                # Extract video name and frame number
                parts = mask_frame_path.stem.split('_frame_')
                if len(parts) != 2:
                    continue

                video_name, frame_num = parts
                key = f"{video_name}_{frame_num}"

                # Find corresponding RGB frame
                rgb_frame_path = rgb_frames.get(key)
                if not rgb_frame_path:
                    print(f"Warning: no matching RGB frame for {mask_frame_path.name}")
                    continue

                try:
                    # Load frames
                    rgb_frame = self.cv2.imread(str(rgb_frame_path))
                    mask_frame = self.cv2.imread(str(mask_frame_path))

                    if rgb_frame is None or mask_frame is None:
                        continue

                    # Resize mask to match RGB if needed
                    mask_frame = self.resize_mask_to_match_rgb(mask_frame, rgb_frame)

                    # Convert mask to YOLO annotations
                    annotations = self.mask_to_yolo_annotations(mask_frame)

                    # Save YOLO label file
                    label_filename = f"{video_name}_frame_{frame_num}.txt"
                    label_path = labels_dir / label_filename

                    with open(label_path, 'w') as f:
                        for ann in annotations:
                            class_id, x_center, y_center, width, height = ann
                            f.write(
                                f"{int(class_id)} "
                                f"{x_center:.6f} {y_center:.6f} "
                                f"{width:.6f} {height:.6f}\n"
                            )

                    total_annotations += len(annotations)
                    processed_frames += 1

                except Exception as e:
                    print(f"Error processing {mask_frame_path}: {e}")

            print(
                f"{split}: {processed_frames} frames processed, "
                f"{total_annotations} pothole annotations created"
            )
            info['labels_dir'] = labels_dir
            info['total_annotations'] = total_annotations

        return structure_info

    def integrate_with_existing_datasets(self, structure_info):
        """Integrate video dataset with existing AndrewMVD and IDD datasets"""
        print("Integrating video dataset with existing datasets...")

        # Create merged dataset directory
        merged_dir = Path("datasets/merged_video")
        merged_images_dir = merged_dir / "images"
        merged_labels_dir = merged_dir / "labels"

        for split in ["train", "val", "test"]:
            (merged_images_dir / split).mkdir(parents=True, exist_ok=True)
            (merged_labels_dir / split).mkdir(parents=True, exist_ok=True)

        # Copy existing merged dataset (AndrewMVD + IDD)
        existing_merged = Path("datasets/merged")
        if existing_merged.exists():
#             print("📋 Copying existing merged dataset...")  # AUTO-FIX: commented non-ASCII content
            for split in ["train", "val", "test"]:
                # Copy images
                existing_images = list((existing_merged / "images" / split).glob("*"))
                for img_path in tqdm(existing_images, desc=f"Copy existing {split} images"):
                    dest_name = f"existing_{img_path.name}"
                    shutil.copy2(img_path, merged_images_dir / split / dest_name)

                # Copy labels
                existing_labels = list((existing_merged / "labels" / split).glob("*.txt"))
                for label_path in tqdm(existing_labels, desc=f"Copy existing {split} labels"):
                    dest_name = f"existing_{label_path.name}"
                    shutil.copy2(label_path, merged_labels_dir / split / dest_name)

        # Add video dataset frames and labels
#         print("🎬 Adding video dataset frames and labels...")  # AUTO-FIX: commented non-ASCII content
        for split, info in structure_info.items():
            if 'rgb_frames_dir' in info and 'labels_dir' in info:
                # Copy RGB frames
                rgb_frames = list(info['rgb_frames_dir'].glob("*.jpg"))
                for frame_path in tqdm(rgb_frames, desc=f"Copy {split} RGB frames"):
                    dest_name = f"video_{frame_path.name}"
                    shutil.copy2(frame_path, merged_images_dir / split / dest_name)

                # Copy YOLO labels
                yolo_labels = list(info['labels_dir'].glob("*.txt"))
                for label_path in tqdm(yolo_labels, desc=f"Copy {split} YOLO labels"):
                    dest_name = f"video_{label_path.name}"
                    shutil.copy2(label_path, merged_labels_dir / split / dest_name)

        # Create updated dataset config
        config = {
            'path': str(merged_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'names': ['pothole'],
            'nc': 1
        }

        config_path = Path("configs/dataset_video.yaml")
        config_path.parent.mkdir(exist_ok=True)

        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)

        print(f"Created updated dataset config: {config_path}")
        return merged_dir, config_path

    def create_training_script(self, config_path):
        """Create a training script for the integrated dataset"""
        training_script = f"""#!/usr/bin/env python3
import os
from ultralytics import YOLO

def train_video_model():
    print("Training on integrated video dataset...")

    # Load dataset config
    dataset_yaml = "{config_path}"

    if not os.path.exists(dataset_yaml):
        print(f"Config not found: {{dataset_yaml}}")
        return

    # Load model
    model = YOLO("yolov8n.pt")

    # Train
    results = model.train(
        data=dataset_yaml,
        epochs=5,
        imgsz=640,
        device="cpu",
        batch=8,
        workers=1,
        project='runs/detect',
        name='video_merged',
        exist_ok=True
    )

    print("Training complete.")
    print("Model saved to: runs/detect/video_merged/weights/best.pt")

if __name__ == "__main__":
    train_video_model()
"""

        script_path = Path("src/train_video_model.py")
        with open(script_path, 'w') as f:
            f.write(training_script)

#         print(f"✅ Created training script: {script_path}")  # AUTO-FIX: commented non-ASCII content
        return script_path

    def create_demo_script(self, model_path="runs/detect/video_merged/weights/best.pt"):
        """Create a demo script for inference on validation frames"""
        demo_script = f'''#!/usr/bin/env python3
import os
import cv2
from ultralytics import YOLO
from pathlib import Path

def run_demo():
    print("Running demo on validation frames...")

    model_path = "{model_path}"
    if not os.path.exists(model_path):
        print(f"Model not found: {{model_path}}")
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
        print(f"Processing {{frame_path.name}}...")

        # Run inference
        results = model(frame_path, conf=0.3, verbose=False)

        # Save annotated image
        if results and len(results) > 0:
            result = results[0]
            annotated = result.plot()
            output_path = output_dir / f"detected_{{frame_path.name}}"
            cv2.imwrite(str(output_path), annotated)

    print(f"Demo complete. Check results in: {{output_dir}}")

if __name__ == "__main__":
    run_demo()
'''

        script_path = Path("src/demo_video_dataset.py")
        with open(script_path, 'w') as f:
            f.write(demo_script)

#         print(f"✅ Created demo script: {script_path}")  # AUTO-FIX: commented non-ASCII content
        return script_path

    def run_full_pipeline(self):
        """Run the complete automated pipeline"""
        print("Starting Video Dataset Integration Pipeline")
        print("=" * 60)

        # Step 1: Scan dataset structure
        structure_info = self.scan_dataset_structure()
        if not structure_info:
            return False

        # Step 2: Extract frames
        structure_info = self.extract_frames_from_videos(structure_info, use_ffmpeg=False)

        # Step 3: Convert masks to YOLO
        structure_info = self.process_masks_to_yolo(structure_info)

        # Step 4: Integrate with existing datasets
        merged_dir, config_path = self.integrate_with_existing_datasets(structure_info)

        # Step 5: Create training script
        training_script = self.create_training_script(config_path)

        # Step 6: Create demo script
        demo_script = self.create_demo_script()

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)
        print("Summary:")
        print("   Video frames extracted: done")
        print("   YOLO annotations created: done")
        print("   Dataset integration: done")
        print(f"   Training script: {training_script}")
        print(f"   Demo script: {demo_script}")
        print("   Config file: {config_path}")
        print("Next steps:")
        print("   1. Run: python src/train_video_model.py")
        print("   2. Run: python src/demo_video_dataset.py")
        print("   3. Check results in outputs/video_dataset_demo/")
        return True


def main():
    parser = argparse.ArgumentParser(description="Process video dataset for pothole detection")
    parser.add_argument("--video-dataset", default="datasets/Video_dataset",
                       help="Path to video dataset")
    parser.add_argument("--fps", type=int, default=1,
                       help="Frames per second to extract")
    parser.add_argument("--run-pipeline", action="store_true",
                       help="Run the full automated pipeline")

    args = parser.parse_args()

    processor = VideoDatasetProcessor(args.video_dataset, args.fps)

    if args.run_pipeline:
        success = processor.run_full_pipeline()
        if not success:
#             print("❌ Pipeline failed")  # AUTO-FIX: commented non-ASCII content
            sys.exit(1)
    else:
        # Interactive mode - scan and show info
        structure_info = processor.scan_dataset_structure()
        if structure_info:
#             print("\n📊 Dataset Structure Summary:")  # AUTO-FIX: commented non-ASCII content
            for split, info in structure_info.items():
                print(f"   {split}: {info['rgb_videos']} RGB videos, {info['mask_videos']} mask videos")


if __name__ == "__main__":
    main()
