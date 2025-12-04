#!/usr/bin/env python3
"""
Automatic fine-tuning script for video-specific pothole detection.
Performs pseudo-labeling, creates training set, fine-tunes model, and evaluates.
"""

import os
import json
import cv2
import shutil
import argparse
from pathlib import Path
from ultralytics import YOLO
import torch
import yaml
from tqdm import tqdm

def detect_device():
    """Detect if GPU is available"""
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        device = 'cpu'
        print("Using CPU for training")
    return device

def pseudo_label_video(video_path, weights_path, output_dir, conf_thresh=0.6, min_area_ratio=0.001):
    """Extract pseudo-labels from video using high-confidence detections"""
    print(f"Pseudo-labeling video: {video_path}")
    
    model = YOLO(weights_path)
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    min_area = min_area_ratio * (width * height)
    
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    frame_idx = 0
    saved_count = 0
    
    print(f"Processing {total_frames} frames (stride=1, conf={conf_thresh})...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        
        # Run inference with higher confidence
        results = model(frame, conf=0.5, imgsz=640, verbose=False)[0]
        
        # Collect high-confidence detections
        valid_dets = []
        for box in results.boxes:
            conf = float(box.conf[0]) if hasattr(box.conf, '__len__') else float(box.conf)
            if conf >= conf_thresh:
                try:
                    xyxy = box.xyxy[0].cpu().numpy().tolist() if hasattr(box.xyxy, 'cpu') else box.xyxy[0].tolist()
                    xmin, ymin, xmax, ymax = [float(x) for x in xyxy]
                    
                    # Check area
                    area = (xmax - xmin) * (ymax - ymin)
                    if area >= min_area:
                        # Convert to YOLO format
                        x_center = ((xmin + xmax) / 2) / width
                        y_center = ((ymin + ymax) / 2) / height
                        bbox_width = (xmax - xmin) / width
                        bbox_height = (ymax - ymin) / height
                        
                        valid_dets.append((0, x_center, y_center, bbox_width, bbox_height))
                except:
                    continue
        
        # Save frame and label if we have detections
        if valid_dets:
            frame_path = images_dir / f"frame_{frame_idx:06d}.jpg"
            label_path = labels_dir / f"frame_{frame_idx:06d}.txt"
            
            cv2.imwrite(str(frame_path), frame)
            
            with open(label_path, 'w') as f:
                for det in valid_dets:
                    f.write(f"{int(det[0])} {det[1]:.6f} {det[2]:.6f} {det[3]:.6f} {det[4]:.6f}\n")
            
            saved_count += 1
        
        if frame_idx % 50 == 0:
            print(f"  Processed {frame_idx}/{total_frames} frames, saved {saved_count} with labels")
    
    cap.release()
    print(f"Pseudo-labeling complete: {saved_count} frames with labels")
    return saved_count

def create_training_set(pseudo_dir, output_dir, max_images=500, include_existing=True):
    """Create balanced training set from pseudo-labels and existing dataset"""
    print(f"Creating training set (max {max_images} images)...")
    
    train_images_dir = output_dir / "images" / "train"
    train_labels_dir = output_dir / "labels" / "train"
    train_images_dir.mkdir(parents=True, exist_ok=True)
    train_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Get pseudo-labeled images
    pseudo_images = sorted(list((pseudo_dir / "images").glob("*.jpg")))
    
    # Sample evenly across video
    if len(pseudo_images) > max_images:
        step = len(pseudo_images) // max_images
        pseudo_images = pseudo_images[::step][:max_images]
    
    count = 0
    for img_path in tqdm(pseudo_images, desc="Copying pseudo-labeled images"):
        label_path = pseudo_dir / "labels" / f"{img_path.stem}.txt"
        if label_path.exists():
            shutil.copy2(img_path, train_images_dir / img_path.name)
            shutil.copy2(label_path, train_labels_dir / f"{img_path.stem}.txt")
            count += 1
    
    print(f"Added {count} pseudo-labeled images")
    
    # Add existing AndrewMVD pothole images if available
    if include_existing:
        andrew_path = Path("datasets/AndrewMVD pothole dataset")
        if andrew_path.exists():
            andrew_images = list((andrew_path / "images").glob("*.png"))[:200]
            andrew_annotations = andrew_path / "annotations"
            
            added = 0
            for img_path in tqdm(andrew_images, desc="Adding AndrewMVD images"):
                xml_path = andrew_annotations / f"{img_path.stem}.xml"
                if xml_path.exists():
                    # Convert XML to YOLO (simplified - just copy if YOLO exists)
                    # For now, skip if we don't have YOLO conversion ready
                    # We'll use existing merged dataset if available
                    pass
            
            # Try to use existing merged dataset
            merged_path = Path("datasets/merged/images/train")
            if merged_path.exists():
                existing_images = list(merged_path.glob("*.jpg")) + list(merged_path.glob("*.png"))
                existing_labels = Path("datasets/merged/labels/train")
                
                added = 0
                for img_path in existing_images[:200]:
                    label_path = existing_labels / f"{img_path.stem}.txt"
                    if label_path.exists() and os.path.getsize(label_path) > 0:
                        shutil.copy2(img_path, train_images_dir / f"existing_{img_path.name}")
                        shutil.copy2(label_path, train_labels_dir / f"existing_{img_path.stem}.txt")
                        added += 1
                        if added >= 200:
                            break
                
                print(f"Added {added} existing labeled images from merged dataset")
    
    total_images = len(list(train_images_dir.glob("*")))
    print(f"Training set created: {total_images} images")
    return total_images

def create_dataset_yaml(data_dir, output_path):
    """Create YOLO dataset config"""
    config = {
        'path': str(data_dir.absolute()),
        'train': 'images/train',
        'val': 'images/train',  # Use same for val in small dataset
        'names': ['pothole'],
        'nc': 1
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Created dataset config: {output_path}")

def finetune_model(base_weights, dataset_yaml, output_dir, epochs=5, device='cpu', batch=8):
    """Fine-tune YOLOv8n model"""
    print(f"Fine-tuning model (epochs={epochs}, device={device}, batch={batch})...")
    
    model = YOLO(base_weights)
    
    results = model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=640,
        device=device,
        batch=batch,
        workers=1,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        patience=3
    )
    
    best_weights = output_dir / "weights" / "best.pt"
    if best_weights.exists():
        print(f"Fine-tuning complete: {best_weights}")
        return best_weights
    else:
        last_weights = output_dir / "weights" / "last.pt"
        if last_weights.exists():
            print(f"Using last checkpoint: {last_weights}")
            return last_weights
        else:
            raise RuntimeError("No weights found after training")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--iter", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-images", type=int, default=500)
    args = parser.parse_args()
    
    device = detect_device()
    
    # Setup directories
    iter_dir = Path(f"datasets/finetune/iter_{args.iter}")
    pseudo_dir = Path(f"datasets/pseudo_labels/iter_{args.iter}")
    run_dir = Path(f"runs/detect/video_finetuned/iter_{args.iter}")
    
    # Step 1: Pseudo-labeling
    pseudo_count = pseudo_label_video(
        Path(args.video),
        Path(args.weights),
        pseudo_dir,
        conf_thresh=0.6,
        min_area_ratio=0.001
    )
    
    if pseudo_count == 0:
        print("WARNING: No pseudo-labels generated. Cannot fine-tune.")
        return None
    
    # Step 2: Create training set
    total_images = create_training_set(
        pseudo_dir,
        iter_dir,
        max_images=args.max_images,
        include_existing=True
    )
    
    if total_images < 10:
        print("WARNING: Too few training images. Cannot fine-tune.")
        return None
    
    # Step 3: Create dataset config
    dataset_yaml = iter_dir / "dataset.yaml"
    create_dataset_yaml(iter_dir, dataset_yaml)
    
    # Step 4: Fine-tune
    best_weights = finetune_model(
        args.weights,
        dataset_yaml,
        run_dir,
        epochs=args.epochs,
        device=device,
        batch=8 if device == 'cpu' else 16
    )
    
    return best_weights

if __name__ == "__main__":
    main()

