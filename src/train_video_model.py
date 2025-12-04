#!/usr/bin/env python3
import os
from ultralytics import YOLO

def train_video_model():
    print("Training on integrated video dataset...")

    # Load dataset config
    dataset_yaml = "configs/dataset_video.yaml"

    if not os.path.exists(dataset_yaml):
        print(f"Config not found: {dataset_yaml}")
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
