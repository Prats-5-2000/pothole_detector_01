#!/usr/bin/env python3
"""
YOLOv8 Video Inference Script for Pothole Detection

This script:
1. Loads a trained YOLO model (expects class 0 = pothole)
2. Processes video frames for pothole detection
3. Draws bounding boxes on detected potholes
4. Saves processed output video
5. Generates JSON report with detection statistics and road quality score
"""

import cv2
import torch
import numpy as np
import json
import argparse
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
import time


class VideoProcessor:
    def __init__(self, model_path="runs/detect/train/weights/best.pt", conf_threshold=0.3):
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.model = None

        # Create outputs directory
        self.outputs_dir = Path("outputs")
        self.outputs_dir.mkdir(exist_ok=True)

    def load_model(self):
        """Load the trained YOLO model"""
        if not self.model_path.exists():
            print(f"❌ Model not found: {self.model_path}")
            print("   Please train the model first: python src/train.py")
            return False

        try:
            print(f"🔄 Loading model: {self.model_path}")
            self.model = YOLO(str(self.model_path))

            # Warm up the model
            dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model(dummy_img, verbose=False)

            print("✅ Model loaded successfully")
            return True
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            return False

    def calculate_road_quality_score(self, detections, frame_area):
        """
        Calculate a simple road quality score based on detections
        Score from 1-5, where 5 is best (no potholes), 1 is worst
        """
        if not detections:
            return 5.0  # Perfect road

        # Calculate total pothole area relative to frame
        total_pothole_area = sum(det['area'] for det in detections)
        pothole_ratio = total_pothole_area / frame_area

        # Calculate average confidence
        avg_confidence = np.mean([det['confidence'] for det in detections])

        # Simple scoring formula
        # More potholes = lower score, lower confidence = slightly lower score
        base_score = max(1.0, 5.0 - (len(detections) * 0.5) - (pothole_ratio * 10))

        # Adjust by confidence (higher confidence = more reliable detection)
        confidence_adjustment = (avg_confidence - 0.5) * 0.5  # Small adjustment

        final_score = min(5.0, max(1.0, base_score + confidence_adjustment))

        return round(final_score, 2)

    def process_video(self, video_path, output_video_path=None, frame_skip=5):
        """
        Process video for pothole detection

        Args:
            video_path: Path to input video
            output_video_path: Path for output video (optional)
            frame_skip: Process every Nth frame (1 = every frame, 5 = every 5th frame)
        """
        video_path = Path(video_path)
        if not video_path.exists():
            print(f"❌ Video file not found: {video_path}")
            return None

        if not self.load_model():
            return None

        print(f"🎬 Processing video: {video_path}")
        print(f"📊 Frame skip: {frame_skip} (processing every {frame_skip}th frame)")

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print("❌ Could not open video file")
            return None

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"📹 Video info: {width}x{height}, {fps} FPS, {total_frames} frames")

        # Prepare output video
        if output_video_path is None:
            output_video_path = self.outputs_dir / "video_out.mp4"

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

        # Detection results storage
        all_detections = []
        frame_count = 0
        processed_frames = 0

        print("🔄 Processing frames..."        with tqdm(total=total_frames, desc="Processing") as pbar:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Process every Nth frame
                if frame_count % frame_skip != 0:
                    # Still write the frame to output video (without detections)
                    out.write(frame)
                    pbar.update(1)
                    continue

                processed_frames += 1

                try:
                    # Run inference
                    results = self.model(frame, conf=self.conf_threshold, verbose=False)

                    # Process detections
                    frame_detections = []
                    frame_with_boxes = frame.copy()

                    if results and len(results) > 0:
                        result = results[0]

                        if result.boxes is not None and len(result.boxes) > 0:
                            for box in result.boxes:
                                # Get bounding box coordinates
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                confidence = box.conf[0].cpu().numpy()
                                class_id = int(box.cls[0].cpu().numpy())

                                # Calculate area
                                bbox_width = x2 - x1
                                bbox_height = y2 - y1
                                area = bbox_width * bbox_height

                                # Store detection
                                detection = {
                                    'frame': frame_count,
                                    'class': 'pothole',
                                    'confidence': float(confidence),
                                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                    'area': float(area)
                                }
                                frame_detections.append(detection)

                                # Draw bounding box
                                cv2.rectangle(frame_with_boxes,
                                            (int(x1), int(y1)),
                                            (int(x2), int(y2)),
                                            (0, 255, 0), 2)

                                # Draw label
                                label = f"Pothole {confidence:.2f}"
                                cv2.putText(frame_with_boxes, label,
                                          (int(x1), int(y1) - 10),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                          (0, 255, 0), 2)

                    # Add frame number
                    cv2.putText(frame_with_boxes, f"Frame: {frame_count}",
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                              (255, 255, 255), 2)

                    # Write frame to output video
                    out.write(frame_with_boxes)

                    # Store detections for this frame
                    if frame_detections:
                        all_detections.extend(frame_detections)

                except Exception as e:
                    print(f"Warning: Error processing frame {frame_count}: {e}")
                    out.write(frame)  # Write original frame if processing fails

                pbar.update(1)

        cap.release()
        out.release()

        print("✅ Video processing completed"
        # Generate report
        report = self.generate_report(all_detections, processed_frames, width * height)

        # Save report
        report_path = self.outputs_dir / "report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"📄 Report saved to: {report_path}")
        print(f"🎬 Output video saved to: {output_video_path}")

        return report

    def generate_report(self, detections, processed_frames, frame_area):
        """Generate JSON report with detection statistics"""
        total_detections = len(detections)

        # Calculate statistics
        if detections:
            avg_confidence = np.mean([d['confidence'] for d in detections])
            avg_area = np.mean([d['area'] for d in detections])
            max_area = max([d['area'] for d in detections])
            min_area = min([d['area'] for d in detections])

            # Group by frame
            detections_by_frame = {}
            for det in detections:
                frame_num = det['frame']
                if frame_num not in detections_by_frame:
                    detections_by_frame[frame_num] = []
                detections_by_frame[frame_num].append(det)
        else:
            avg_confidence = 0.0
            avg_area = 0.0
            max_area = 0.0
            min_area = 0.0
            detections_by_frame = {}

        # Calculate road quality score
        road_quality_score = self.calculate_road_quality_score(detections, frame_area)

        report = {
            'summary': {
                'total_frames_processed': processed_frames,
                'total_detections': total_detections,
                'average_confidence': float(avg_confidence),
                'average_bbox_area': float(avg_area),
                'max_bbox_area': float(max_area),
                'min_bbox_area': float(min_area),
                'road_quality_score': road_quality_score,
                'quality_description': self.get_quality_description(road_quality_score)
            },
            'detections': detections,
            'detections_by_frame': detections_by_frame
        }

        return report

    def get_quality_description(self, score):
        """Convert numeric score to descriptive text"""
        if score >= 4.5:
            return "Excellent - Road in very good condition"
        elif score >= 3.5:
            return "Good - Minor road imperfections"
        elif score >= 2.5:
            return "Fair - Some potholes present"
        elif score >= 1.5:
            return "Poor - Multiple potholes detected"
        else:
            return "Very Poor - Road requires immediate repair"


def main():
    parser = argparse.ArgumentParser(description="Run pothole detection on video")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--model", default="runs/detect/train/weights/best.pt",
                       help="Path to trained model")
    parser.add_argument("--output", help="Path for output video (optional)")
    parser.add_argument("--frame-skip", type=int, default=5,
                       help="Process every Nth frame (default: 5)")
    parser.add_argument("--conf", type=float, default=0.3,
                       help="Confidence threshold (default: 0.3)")

    args = parser.parse_args()

    # Create processor
    processor = VideoProcessor(args.model, args.conf)

    # Process video
    start_time = time.time()
    report = processor.process_video(args.video, args.output, args.frame_skip)
    end_time = time.time()

    if report:
        print("
🎯 Processing Summary:"        print(f"   Processing time: {end_time - start_time:.2f} seconds")
        print(f"   Frames processed: {report['summary']['total_frames_processed']}")
        print(f"   Potholes detected: {report['summary']['total_detections']}")
        print(".2f"        print(f"   Road quality score: {report['summary']['road_quality_score']}/5")
        print(f"   Assessment: {report['summary']['quality_description']}")

        print("
📁 Output files:"        print("   Video: outputs/video_out.mp4"        print("   Report: outputs/report.json"

        print("
🚀 Next steps:"        print("   1. Open the output video to see detections")
        print("   2. Check the JSON report for detailed statistics"        print("   3. Try different videos: python src/inference_video.py --video path/to/video.mp4"
    else:
        print("❌ Video processing failed")


if __name__ == "__main__":
    main()
