#!/usr/bin/env python3
"""
Dataset Preparation Script for Pothole Detection

This script:
1. Processes AndrewMVD pothole dataset (Pascal VOC XML → YOLO)
2. Processes IDD Lite dataset (Indian road scenes for context)
3. Creates merged YOLO dataset with 80/10/10 split
4. Generates configs/dataset.yaml

Classes:
0: pothole (from AndrewMVD dataset)
"""

import os
import shutil
import numpy as np
import cv2
import xml.etree.ElementTree as ET
from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml
from tqdm import tqdm
import argparse


class DatasetPreparator:
    def __init__(self, idd_dir="IDD Lite", potholes_dir="AndrewMVD pothole dataset ", target_dir="datasets/merged"):
        self.idd_dir = Path("datasets") / idd_dir
        self.potholes_dir = Path("datasets") / potholes_dir
        self.target_dir = Path(target_dir)
        self.images_dir = self.target_dir / "images"
        self.labels_dir = self.target_dir / "labels"

        # Create directories
        for split in ["train", "val", "test"]:
            (self.images_dir / split).mkdir(parents=True, exist_ok=True)
            (self.labels_dir / split).mkdir(parents=True, exist_ok=True)

    def parse_pascal_voc_xml(self, xml_path):
        """Parse Pascal VOC XML file and return YOLO format annotations"""
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()

            # Get image dimensions
            size = root.find('size')
            width = int(size.find('width').text)
            height = int(size.find('height').text)

            annotations = []

            # Parse each object
            for obj in root.findall('object'):
                name = obj.find('name').text
                if name.lower() == 'pothole':  # Only process pothole objects
                    bbox = obj.find('bndbox')
                    xmin = float(bbox.find('xmin').text)
                    ymin = float(bbox.find('ymin').text)
                    xmax = float(bbox.find('xmax').text)
                    ymax = float(bbox.find('ymax').text)

                    # Convert to YOLO format (normalized coordinates)
                    x_center = ((xmin + xmax) / 2) / width
                    y_center = ((ymin + ymax) / 2) / height
                    bbox_width = (xmax - xmin) / width
                    bbox_height = (ymax - ymin) / height

                    # Class 0 = pothole
                    annotations.append([0, x_center, y_center, bbox_width, bbox_height])

            return annotations, (width, height)

        except Exception as e:
            print(f"Warning: Could not parse {xml_path}: {e}")
            return [], (0, 0)

    def process_pothole_image(self, image_path, xml_path):
        """Process AndrewMVD pothole dataset image with XML annotations"""
        try:
            # Parse XML for annotations
            annotations, (width, height) = self.parse_pascal_voc_xml(xml_path)

            return {
                'image_path': image_path,
                'annotations': annotations,
                'shape': (width, height),
                'source': 'potholes'
            }

        except Exception as e:
            print(f"Warning: Could not process pothole image {image_path}: {e}")
            return None

    def process_idd_image(self, image_path):
        """Process IDD Lite image (no labels, just for context)"""
        try:
            # Load image to get dimensions
            image = cv2.imread(str(image_path))
            if image is None:
                return None

            h, w = image.shape[:2]

            return {
                'image_path': image_path,
                'annotations': [],  # Empty annotations for context images
                'shape': (w, h),    # Note: cv2 uses (w, h) order
                'source': 'idd'
            }

        except Exception as e:
            print(f"Warning: Could not process IDD image {image_path}: {e}")
            return None

    def prepare_dataset(self):
        """Main dataset preparation function"""
        print("🚀 Starting unified dataset preparation...")

        # Collect all data from both datasets
        all_data = []

        # Process AndrewMVD pothole dataset
        print("🔄 Processing AndrewMVD pothole dataset...")
        pothole_images = list((self.potholes_dir / "images").glob("*.png"))
        pothole_count = 0

        for img_path in tqdm(pothole_images, desc="Pothole images"):
            xml_path = self.potholes_dir / "annotations" / f"{img_path.stem}.xml"
            if xml_path.exists():
                result = self.process_pothole_image(img_path, xml_path)
                if result:
                    all_data.append(result)
                    pothole_count += 1

        print(f"✅ Processed {pothole_count} pothole images with real annotations")

        # Process IDD Lite dataset (for context)
        print("🔄 Processing IDD Lite dataset...")
        idd_images = []
        idd_images.extend(list((self.idd_dir / "leftImg8bit" / "train").glob("**/*.jpg")))
        idd_images.extend(list((self.idd_dir / "leftImg8bit" / "val").glob("**/*.jpg")))
        idd_images.extend(list((self.idd_dir / "leftImg8bit" / "test").glob("**/*.jpg")))

        idd_count = 0
        for img_path in tqdm(idd_images[:1000], desc="IDD context images"):  # Limit to 1000 for balance
            result = self.process_idd_image(img_path)
            if result:
                all_data.append(result)
                idd_count += 1

        print(f"✅ Processed {idd_count} IDD images for context (no labels)")

        # Shuffle and create 80/10/10 split across both datasets combined
        print("🔀 Creating 80/10/10 split across combined dataset...")
        np.random.shuffle(all_data)

        n_total = len(all_data)
        n_train = int(0.8 * n_total)
        n_val = int(0.1 * n_total)
        n_test = n_total - n_train - n_val

        train_data = all_data[:n_train]
        val_data = all_data[n_train:n_train + n_val]
        test_data = all_data[n_train + n_val:]

        splits = {
            'train': train_data,
            'val': val_data,
            'test': test_data
        }

        print("📝 Generating YOLO annotations...")

        # Copy files and create annotations
        for split_name, split_data in splits.items():
            print(f"💾 Processing {split_name} split ({len(split_data)} images)...")

            for i, item in enumerate(tqdm(split_data, desc=f"Copying {split_name}")):
                # Copy image
                if item['image_path'].suffix.lower() == '.png':
                    img_dest = self.images_dir / split_name / f"{i:06d}.png"
                else:
                    img_dest = self.images_dir / split_name / f"{i:06d}.jpg"

                shutil.copy2(item['image_path'], img_dest)

                # Create annotation file
                label_dest = self.labels_dir / split_name / f"{i:06d}.txt"

                with open(label_dest, 'w') as f:
                    # Write annotations
                    for ann in item['annotations']:
                        class_id, x_center, y_center, width, height = ann
                        f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

        # Generate dataset config
        self.create_dataset_config()

        # Print summary
        self.print_summary(splits, pothole_count, idd_count)

    def create_dataset_config(self):
        """Create dataset.yaml config file"""
        config = {
            'path': str(self.target_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'names': {
                0: 'pothole'
            },
            'nc': 1
        }

        config_path = Path("configs/dataset.yaml")
        config_path.parent.mkdir(exist_ok=True)

        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)

        print(f"✅ Created dataset config: {config_path}")

    def print_summary(self, splits, pothole_count, idd_count):
        """Print dataset preparation summary"""
        print("\n" + "="*50)
        print("🎯 UNIFIED DATASET PREPARATION COMPLETE")
        print("="*50)

        total_images = sum(len(data) for data in splits.values())

        # Count labeled vs unlabeled images
        labeled_images = 0
        total_annotations = 0

        for split_name, split_data in splits.items():
            pothole_imgs = 0
            annotations = 0
            for item in split_data:
                if item['annotations']:
                    pothole_imgs += 1
                    annotations += len(item['annotations'])

            labeled_images += pothole_imgs
            total_annotations += annotations

            print(f"{split_name.upper()}: {len(split_data)} images, {pothole_imgs} with potholes ({annotations} total annotations)")

        print(f"\n📊 SUMMARY:")
        print(f"   AndrewMVD pothole images: {pothole_count}")
        print(f"   IDD Lite context images: {idd_count}")
        print(f"   Total merged images: {total_images}")
        print(f"   Images with pothole labels: {labeled_images}")
        print(f"   Context images (no labels): {total_images - labeled_images}")
        print(f"   Total pothole annotations: {total_annotations}")
        print(f"   Dataset saved to: {self.target_dir}")

        print("
🚀 Next steps:"        print("   1. Run: python src/train.py"        print("   2. Or manually review: datasets/merged/images/train/"
        print("   3. Empty .txt files are normal for context images"


def main():
    parser = argparse.ArgumentParser(description="Prepare unified pothole detection dataset")
    parser.add_argument("--idd-dir", default="IDD Lite", help="IDD Lite dataset directory name")
    parser.add_argument("--potholes-dir", default="AndrewMVD pothole dataset ", help="AndrewMVD pothole dataset directory name")
    parser.add_argument("--target", default="datasets/merged", help="Target dataset directory")

    args = parser.parse_args()

    # Check if source directories exist
    idd_path = Path("datasets") / args.idd_dir
    potholes_path = Path("datasets") / args.potholes_dir

    if not idd_path.exists():
        print(f"❌ IDD directory not found: {idd_path}")
        return

    if not potholes_path.exists():
        print(f"❌ Potholes directory not found: {potholes_path}")
        return

    # Create preparator and run
    preparator = DatasetPreparator(args.idd_dir, args.potholes_dir, args.target)
    preparator.prepare_dataset()


if __name__ == "__main__":
    main()
