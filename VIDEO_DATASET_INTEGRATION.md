# Video Dataset Integration Guide

## 🎬 Overview

This guide explains how to integrate the `datasets/Video_dataset/` into your existing pothole detection pipeline. The video dataset contains RGB videos and corresponding mask videos for pothole annotation.

## 📊 Dataset Structure

```
datasets/Video_dataset/
├── train/
│   ├── rgb/     # 372 RGB videos (.mp4)
│   └── mask/    # 372 mask videos (.mp4)
├── val/
│   ├── rgb/     # 124 RGB videos (.mp4)
│   └── mask/    # 124 mask videos (.mp4)
└── test/
    ├── rgb/     # 123 RGB videos (.mp4)
    └── mask/    # 123 mask videos (.mp4)
```

**Total: 619 RGB videos + 619 mask videos**

## 🚀 Automated Pipeline

### Step 1: Install Dependencies

```bash
pip3 install opencv-python scikit-image ultralytics tqdm numpy pillow matplotlib
```

### Step 2: Run Automated Processing

```bash
python3 automate_video_integration.py
```

**What this does:**
1. ✅ Validates dataset structure
2. 🎬 Extracts frames at 1 FPS from all videos
3. 🎭 Converts mask frames to YOLO bounding boxes
4. 🔗 Integrates with existing datasets (AndrewMVD + IDD)
5. 🤖 Trains YOLOv8n model
6. 🎯 Generates demo results

## 📁 Output Structure

After processing, you'll have:

```
datasets/Video_dataset/
├── train/
│   ├── rgb_frames/     # ~3,720 JPG frames (1 FPS × 10s avg × 372 videos)
│   ├── mask_frames/    # ~3,720 PNG frames
│   └── labels_yolo/    # YOLO .txt annotations
├── val/
│   └── ... (same structure)
└── test/
    └── ... (same structure)

datasets/merged_video/          # Combined dataset
├── images/train/               # All training images
├── images/val/                 # All validation images
├── images/test/                # All test images
└── labels/train/               # All training labels

configs/dataset_video.yaml      # Dataset configuration

runs/detect/video_merged/       # Training results
└── weights/
    ├── best.pt                 # Best model weights
    └── last.pt                 # Final model weights

outputs/video_dataset_demo/     # Demo results
└── detected_*.jpg             # Annotated validation frames
```

## 🔧 Manual Processing (If Automation Fails)

### Step A: Extract Frames

```bash
python3 src/video_dataset_processor.py --run-pipeline
```

This extracts frames from all videos and converts masks to YOLO format.

### Step B: Train Model

```bash
python3 src/train_video_model.py
```

Trains YOLOv8n for 5 epochs on the integrated dataset.

### Step C: Run Demo

```bash
python3 src/demo_video_dataset.py
```

Processes validation frames and saves annotated results.

## 📊 Processing Details

### Frame Extraction
- **Rate**: 1 FPS (every 1 second)
- **Format**: RGB → JPG, Masks → PNG
- **Naming**: `{video_name}_frame_{frame_number:06d}.{ext}`
- **Example**: `0081_frame_000001.jpg`, `0081_frame_000001.png`

### Mask Processing
- **Method**: Connected component analysis
- **Min Size**: 100 pixels (filters noise)
- **Format**: YOLO bounding boxes (class 0 = pothole)
- **Output**: `{video_name}_frame_{frame_number:06d}.txt`

### Dataset Integration
- **Combined**: Video dataset + AndrewMVD + IDD Lite
- **Classes**: 1 (pothole)
- **Split**: 80/10/10 across all data
- **Resolution**: Original video resolution preserved

## 🎯 Expected Results

### Training Performance
- **Model**: YOLOv8n (smallest, fastest)
- **Epochs**: 5
- **mAP@0.5**: Expected 0.3-0.7 (depends on video quality)
- **Training Time**: ~10-30 minutes on CPU

### Demo Output
- **Input**: 10 validation frames
- **Output**: Annotated images with pothole bounding boxes
- **Format**: Green rectangles around detected potholes
- **Location**: `outputs/video_dataset_demo/`

## 🚨 Troubleshooting

### "Module not found"
```bash
pip3 install opencv-python scikit-image ultralytics tqdm
```

### "No videos found"
- Check: `datasets/Video_dataset/` exists
- Check: Each split has `rgb/` and `mask/` subdirectories
- Check: Videos are `.mp4` format

### "Frame extraction fails"
- Videos might be corrupted
- Try with smaller batch: modify `video_dataset_processor.py`
- Check disk space (videos → frames = ~10x expansion)

### "Training fails"
- Check: `configs/dataset_video.yaml` exists
- Check: GPU memory if using GPU
- Reduce batch size in training script

### "Demo shows no detections"
- Model needs more training epochs
- Lower confidence threshold in demo script
- Check if validation frames have visible potholes

## 🔍 Validation

### Check Dataset Integrity
```bash
python3 src/video_dataset_processor_simple.py
```

### Verify Frame Extraction
```bash
ls datasets/Video_dataset/train/rgb_frames/ | head -5
ls datasets/Video_dataset/train/mask_frames/ | head -5
ls datasets/Video_dataset/train/labels_yolo/ | head -5
```

### Check YOLO Labels
```bash
head -3 datasets/Video_dataset/train/labels_yolo/*.txt | head -5
```

### Test Model
```bash
python3 -c "
from ultralytics import YOLO
model = YOLO('runs/detect/video_merged/weights/best.pt')
results = model('datasets/Video_dataset/val/rgb_frames/frame_000001.jpg')
print('Detections:', len(results[0].boxes) if results[0].boxes else 0)
"
```

## 🚀 Usage After Integration

### Run Inference on Images
```python
from ultralytics import YOLO

# Load trained model
model = YOLO('runs/detect/video_merged/weights/best.pt')

# Detect potholes
results = model('path/to/road_image.jpg')

# Process results
for result in results:
    boxes = result.boxes  # Bounding boxes
    for box in boxes:
        print(f"Pothole: {box.xyxy[0]} confidence: {box.conf[0]:.2f}")
```

### Run Inference on Videos
```bash
python3 src/inference_video.py --video path/to/road_video.mp4 --model runs/detect/video_merged/weights/best.pt
```

### Export Model
```python
model = YOLO('runs/detect/video_merged/weights/best.pt')
model.export(format='onnx')  # For deployment
```

## 📈 Performance Expectations

### Dataset Scale
- **Training Images**: ~4,000+ (video frames + existing datasets)
- **Validation Images**: ~500+
- **Test Images**: ~500+

### Model Performance
- **Precision**: 0.4-0.8 (depends on video quality)
- **Recall**: 0.3-0.7
- **mAP@0.5**: 0.3-0.6

### Inference Speed
- **CPU**: 2-5 FPS
- **GPU**: 10-30 FPS
- **Frame Size**: 640×640

## 🎯 Next Steps

1. **Improve Model**: Train longer (10-20 epochs)
2. **Add Augmentation**: Data augmentation in training
3. **Fine-tune**: Adjust confidence thresholds
4. **Deploy**: Export to mobile/web
5. **Evaluate**: Test on real road videos

## 📞 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Verify all dependencies are installed
3. Ensure dataset structure matches expectations
4. Check file permissions and disk space
5. Run individual steps manually to isolate issues

---

**🎉 Your video dataset is now integrated! The model can detect potholes from both static images and video frames.**
