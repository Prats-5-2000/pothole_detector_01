# Pothole Detection MVP Pipeline

A complete machine learning pipeline for detecting potholes in road videos using YOLOv8 and the IDD Lite dataset.

## 🚀 Quick Start (3 Steps)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset
```bash
python src/prepare_dataset.py
```

### 3. Train Model
```bash
python src/train.py
```

### 4. Run Detection on Video
```bash
python src/inference_video.py --video path/to/your/video.mp4
```

---

## 📁 What Each File Does

### `src/prepare_dataset.py`
- **What it does**: Converts the IDD Lite dataset (semantic segmentation) into YOLO object detection format
- **Input**: `datasets/idd20k_lite/` (images and segmentation masks)
- **Output**: `datasets/combined/` (YOLO-formatted dataset) + `configs/dataset.yaml`
- **Time**: ~5-10 minutes
- **What to expect**: Creates train/val/test splits with synthetic pothole annotations for demo

### `src/train.py`
- **What it does**: Trains YOLOv8 model to detect potholes
- **Input**: `configs/dataset.yaml` (dataset config)
- **Output**: `runs/detect/train/weights/best.pt` (trained model)
- **Time**: ~30-60 minutes on CPU
- **What to expect**: YOLOv8 nano model training with progress bars

### `src/inference_video.py`
- **What it does**: Processes videos to find potholes and creates reports
- **Input**: Any video file + trained model
- **Output**: `outputs/video_detected.mp4` + `outputs/report.json`
- **Time**: ~1-5 minutes depending on video length
- **What to expect**: Video with green bounding boxes around detected potholes + detailed JSON statistics

---

## 🎯 How to Run Each Step

### Step 1: Dataset Preparation
```bash
# In Cursor terminal, run:
python src/prepare_dataset.py
```

**What happens:**
- Reads IDD Lite images and masks
- Creates YOLO format dataset in `datasets/combined/`
- Generates config file `configs/dataset.yaml`
- Shows how many labeled/unlabeled images exist

**Expected output:**
```
🚀 Starting dataset preparation...
📁 Found images: Train=1403, Val=204, Test=404
✅ Created dataset config: configs/dataset.yaml
🎯 DATASET PREPARATION COMPLETE
```

### Step 2: Training
```bash
# After dataset prep, run:
python src/train.py
```

**What happens:**
- Downloads yolov8n.pt model (23MB)
- Trains for 10 epochs on your dataset
- Saves best model to `runs/detect/train/weights/best.pt`

**Expected output:**
```
🚀 Starting YOLOv8 Training for Pothole Detection
🔄 Loading YOLO model...
🏃 Starting training...
✅ Training completed!
📁 Model saved to: runs/detect/train/weights/best.pt
```

### Step 3: Video Inference
```bash
# Replace with your video path:
python src/inference_video.py --video /path/to/your/road_video.mp4
```

**What happens:**
- Processes every 5th frame for speed
- Draws green boxes around detected potholes
- Creates JSON report with statistics

**Expected output:**
```
🎬 Processing video: /path/to/your/road_video.mp4
🔄 Loading model: runs/detect/train/weights/best.pt
🎯 Processing Summary:
   Processing time: 45.23 seconds
   Frames processed: 240
   Potholes detected: 12
   Average confidence: 0.67
   Road quality score: 3.2/5
   Assessment: Fair - Some potholes present
```

---

## 📊 What You Get As Output

### After Dataset Preparation:
- `datasets/combined/images/train/` - Training images
- `datasets/combined/labels/train/` - YOLO annotation files (.txt)
- `configs/dataset.yaml` - Dataset configuration

### After Training:
- `runs/detect/train/weights/best.pt` - Your trained model
- `runs/detect/train/results.png` - Training graphs
- Various training logs and checkpoints

### After Video Inference:
- `outputs/your_video_detected.mp4` - Video with pothole boxes
- `outputs/your_video_report.json` - Detailed statistics:

```json
{
  "summary": {
    "total_frames_processed": 240,
    "total_detections": 12,
    "average_confidence": 0.67,
    "road_quality_score": 3.2,
    "quality_description": "Fair - Some potholes present"
  },
  "detections": [
    {
      "frame": 45,
      "confidence": 0.78,
      "bbox": [120, 340, 180, 380]
    }
  ]
}
```

---

## 🚨 Errors You Might Hit & How to Fix

### "Module 'ultralytics' not found"
**Fix:** `pip install ultralytics`

### "No CUDA available" (Expected on Mac)
**Fix:** This is normal! The code automatically uses CPU. Training will be slower but works fine.

### "Dataset config not found"
**Fix:** Run `python src/prepare_dataset.py` first

### "Model weights not found"
**Fix:** Run `python src/train.py` first

### "Video file not found"
**Fix:** Provide correct path: `--video /full/path/to/video.mp4`

### "No space left on device"
**Fix:** The dataset is ~2GB. Free up space or use smaller batch size in training.

---

## 🔧 Customization Options

### Change Training Settings:
```bash
# Train for more epochs
python src/train.py --epochs 20

# Use different batch size
python src/train.py --batch-size 4

# Use larger model (slower)
python src/train.py --model yolov8s.pt
```

### Change Detection Settings:
```bash
# Process every frame (slower but more accurate)
python src/inference_video.py --video video.mp4 --frame-skip 1

# Lower confidence threshold (more detections)
python src/inference_video.py --video video.mp4 --conf 0.1

# Higher confidence threshold (fewer but more certain detections)
python src/inference_video.py --video video.mp4 --conf 0.5
```

---

## 📈 Understanding the Results

### Road Quality Score (1-5):
- **5.0**: Excellent - Road in very good condition
- **4.0**: Good - Minor imperfections
- **3.0**: Fair - Some potholes present
- **2.0**: Poor - Multiple potholes
- **1.0**: Very Poor - Needs immediate repair

### Detection Confidence:
- **0.8+**: Very confident detection
- **0.5-0.8**: Moderate confidence
- **<0.5**: Low confidence (might be noise)

### Bounding Box Area:
- Smaller boxes = smaller potholes
- Larger boxes = bigger potholes
- Average area helps assess severity

---

## 🎯 Next Steps After MVP

1. **Real Annotations**: Replace synthetic labels with hand-labeled potholes using [LabelImg](https://github.com/heartexlabs/labelImg)

2. **Better Dataset**: Add more diverse road images from different regions

3. **Model Improvements**:
   - Train longer (`--epochs 50`)
   - Use larger model (`yolov8m.pt`)
   - Add data augmentation

4. **Production Deployment**:
   - Convert to TensorFlow.js for web
   - Deploy to mobile app
   - Add real-time video processing

---

## 🆘 Need Help?

1. Check the error messages - they tell you exactly what's wrong
2. Make sure all files are in the correct locations
3. Run steps in order: Prepare → Train → Infer
4. All processing happens on your Mac CPU (no GPU needed)

Happy pothole detecting! 🕳️🚗
