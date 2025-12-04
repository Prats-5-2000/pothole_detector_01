#!/usr/bin/env python3
"""
Fine-tune YOLOv8 model on video-specific pseudo-labels.

This script:
1. Runs inference on all video frames to collect high-confidence detections
2. Creates pseudo-labels in YOLO format
3. Fine-tunes the model on these pseudo-labels + existing dataset
4. Returns path to fine-tuned weights
"""

import os
import cv2
import json
import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO
import numpy as np
import torch


def detect_gpu():
    """Detect if GPU is available"""
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0)
    else:
        return "cpu", "CPU only"


def extract_pseudo_labels(video_path, weights_path, output_dir, conf_thresh=0.6, min_area_ratio=0.001):
    """
    Extract high-confidence detections from video as pseudo-labels.
    
    Returns:
        num_frames_processed, num_labels_created, list of (frame_idx, image_path, label_path)
    """
    print(f"Extracting pseudo-labels from {video_path}...")
    
    model = YOLO(weights_path)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    min_area = min_area_ratio * width * height
    
    # Create output directories
    images_dir = Path(output_dir) / "images"
    labels_dir = Path(output_dir) / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    frame_idx = 0
    num_labels = 0
    labeled_frames = []
    
    print(f"Processing {total_frames} frames at {fps} FPS, resolution {width}x{height}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        
        # Run inference with higher confidence threshold
        results = model(frame, conf=0.5, imgsz=640, verbose=False)[0]
        
        # Collect high-confidence detections
        annotations = []
        for box in results.boxes:
            conf = float(box.conf[0]) if hasattr(box.conf, '__len__') else float(box.conf)
            
            if conf < conf_thresh:
                continue
            
            # Get bbox in YOLO format
            try:
                xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy, 'cpu') else box.xyxy[0].numpy()
                xmin, ymin, xmax, ymax = [float(x) for x in xyxy]
            except:
                continue
            
            # Calculate area
            bbox_area = (xmax - xmin) * (ymax - ymin)
            if bbox_area < min_area:
                continue
            
            # Convert to YOLO format (normalized)
            x_center = ((xmin + xmax) / 2) / width
            y_center = ((ymin + ymax) / 2) / height
            bbox_width = (xmax - xmin) / width
            bbox_height = (ymax - ymin) / height
            
            # Class 0 = pothole
            annotations.append([0, x_center, y_center, bbox_width, bbox_height])
        
        # Save frame and label if we have detections
        if annotations:
            frame_filename = f"frame_{frame_idx:06d}.jpg"
            label_filename = f"frame_{frame_idx:06d}.txt"
            
            image_path = images_dir / frame_filename
            label_path = labels_dir / label_filename
            
            cv2.imwrite(str(image_path), frame)
            
            with open(label_path, 'w') as f:
                for ann in annotations:
                    f.write(f"{int(ann[0])} {ann[1]:.6f} {ann[2]:.6f} {ann[3]:.6f} {ann[4]:.6f}\n")
            
            num_labels += len(annotations)
            labeled_frames.append((frame_idx, str(image_path), str(label_path)))
        
        if frame_idx % 50 == 0:
            print(f"  Processed {frame_idx}/{total_frames} frames, {len(labeled_frames)} labeled frames, {num_labels} total labels")
    
    cap.release()
    
    print(f"Extracted {num_labels} pseudo-labels from {len(labeled_frames)} frames")
    return len(labeled_frames), num_labels, labeled_frames


def create_finetune_dataset(pseudo_labels_dir, output_dir, max_images=500, include_existing=True):
    """
    Create a balanced fine-tuning dataset from pseudo-labels and existing dataset.
    """
    print(f"Creating fine-tuning dataset in {output_dir}...")
    
    images_dir = Path(output_dir) / "images"
    labels_dir = Path(output_dir) / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect pseudo-labeled frames
    pseudo_images_dir = Path(pseudo_labels_dir) / "images"
    pseudo_labels_dir_path = Path(pseudo_labels_dir) / "labels"
    pseudo_images = list(pseudo_images_dir.glob("*.jpg")) if pseudo_images_dir.exists() else []
    pseudo_labels = list(pseudo_labels_dir_path.glob("*.txt")) if pseudo_labels_dir_path.exists() else []
    
    # Sample evenly across video (up to max_images)
    if len(pseudo_images) > max_images:
        step = max(1, len(pseudo_images) // max_images)
        pseudo_images = sorted(pseudo_images)[::step][:max_images]
        pseudo_labels = [pseudo_labels_dir_path / (img.stem + ".txt") for img in pseudo_images]
    else:
        # Match labels to images
        pseudo_labels = [pseudo_labels_dir_path / (img.stem + ".txt") for img in pseudo_images]
    
    # Copy pseudo-labeled data
    count = 0
    for img_path, label_path in zip(pseudo_images, pseudo_labels):
        if label_path.exists():
            dest_img = images_dir / f"pseudo_{count:06d}.jpg"
            dest_label = labels_dir / f"pseudo_{count:06d}.txt"
            shutil.copy2(img_path, dest_img)
            shutil.copy2(label_path, dest_label)
            count += 1
    
    print(f"  Added {count} pseudo-labeled frames")
    
    # Add existing positive examples if available
    if include_existing:
        existing_dirs = [
            Path("datasets/AndrewMVD pothole dataset/images"),
            Path("datasets/merged/images/train"),
        ]
        
        added_existing = 0
        max_existing = 200
        
        for existing_dir in existing_dirs:
            if not existing_dir.exists():
                continue
            
            # Find images with corresponding labels
            for img_path in existing_dir.glob("*.jpg"):
                if added_existing >= max_existing:
                    break
                
                # Try to find corresponding label
                label_path = None
                for label_dir in [existing_dir.parent / "labels", existing_dir.parent.parent / "labels" / existing_dir.name]:
                    potential_label = label_dir / (img_path.stem + ".txt")
                    if potential_label.exists() and potential_label.stat().st_size > 0:
                        label_path = potential_label
                        break
                
                if label_path:
                    dest_img = images_dir / f"existing_{added_existing:06d}.jpg"
                    dest_label = labels_dir / f"existing_{added_existing:06d}.txt"
                    shutil.copy2(img_path, dest_img)
                    shutil.copy2(label_path, dest_label)
                    added_existing += 1
        
        print(f"  Added {added_existing} existing positive examples")
    
    total_images = len(list(images_dir.glob("*.jpg")))
    print(f"Total fine-tuning dataset: {total_images} images")
    
    return total_images


def finetune_model(base_weights, dataset_dir, output_dir, epochs=5, imgsz=640, batch=8):
    """
    Fine-tune YOLOv8 model on the dataset.
    """
    print(f"Fine-tuning model from {base_weights}...")
    
    device, device_name = detect_gpu()
    print(f"Using device: {device_name}")
    
    # Create dataset config
    dataset_yaml = Path(output_dir) / "dataset.yaml"
    with open(dataset_yaml, 'w') as f:
        f.write(f"""path: {Path(dataset_dir).absolute()}
train: images
val: images
test: images

names:
  0: pothole

nc: 1
""")
    
    # Load model
    model = YOLO(base_weights)
    
    # Fine-tune
    results = model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=1 if device == "cpu" else 4,
        project=str(Path(output_dir).parent),
        name=Path(output_dir).name,
        exist_ok=True,
        patience=3,
        save=True,
        verbose=True
    )
    
    best_weights = Path(output_dir) / "weights" / "best.pt"
    if not best_weights.exists():
        best_weights = Path(output_dir) / "weights" / "last.pt"
    
    print(f"Fine-tuning complete. Best weights: {best_weights}")
    return str(best_weights)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--weights", required=True, help="Base model weights")
    parser.add_argument("--iter", type=int, default=1, help="Iteration number")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--max-images", type=int, default=500, help="Max images for fine-tuning")
    args = parser.parse_args()
    
    # Create iteration directories
    iter_dir = Path(f"datasets/finetune/iter_{args.iter}")
    pseudo_dir = Path(f"datasets/pseudo_labels/iter_{args.iter}")
    output_dir = Path(f"runs/detect/video_finetuned/iter_{args.iter}")
    
    # Step 1: Extract pseudo-labels
    num_frames, num_labels, labeled_frames = extract_pseudo_labels(
        args.video, args.weights, pseudo_dir, conf_thresh=0.6
    )
    
    if num_labels == 0:
        print("WARNING: No pseudo-labels extracted. Cannot fine-tune.")
        return None
    
    # Step 2: Create fine-tuning dataset
    total_images = create_finetune_dataset(pseudo_dir, iter_dir, max_images=args.max_images)
    
    # Step 3: Fine-tune
    best_weights = finetune_model(
        args.weights, iter_dir, output_dir,
        epochs=args.epochs, batch=args.batch
    )
    
    return best_weights


if __name__ == "__main__":
    main()
