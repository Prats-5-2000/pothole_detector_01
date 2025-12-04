#!/usr/bin/env python3
"""
Training script for YOLOv8 pothole detection (MVP-friendly)

- Loads merged dataset from configs/dataset.yaml
- Trains YOLOv8n (smallest, fastest) on CPU
- Saves model weights to runs/detect/train/weights/
- Clear logs and error handling for beginners
"""

import os
from ultralytics import YOLO
import argparse


def train(model_path="yolov8n.pt", epochs=5, imgsz=640):
    print("🚀 Starting YOLOv8 training...")
    print(f"📦 Model: {model_path}")
    print(f"📘 Epochs: {epochs}")
    print(f"📐 Image Size: {imgsz}")

    # Use dataset config
    dataset_yaml = "configs/dataset.yaml"

    if not os.path.exists(dataset_yaml):
        print(f"❌ dataset.yaml not found at {dataset_yaml}")
        print("Make sure you ran src/prepare_dataset.py first.")
        return

    print(f"📄 Using dataset: {dataset_yaml}")

    # Load model
    try:
        model = YOLO(model_path)
    except Exception as e:
        print("❌ Failed to load YOLO model. Error:")
        print(e)
        return

    print("🔧 Training on CPU (this may take a few minutes)...")

    # Train the model
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        device="cpu",       # Mac CPU
        workers=1,          # CPU friendly
        batch=8             # Small batch size
    )

    print("\n🎉 Training complete!")
    print("📁 Find your model weights here:")
    print("   runs/detect/train/weights/best.pt")
    print("   runs/detect/train/weights/last.pt")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Pothole Model")
    parser.add_argument("--model", default="yolov8n.pt", help="Model to start training from")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution")

    args = parser.parse_args()

    train(
        model_path=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz
    )


if __name__ == "__main__":
    main()
