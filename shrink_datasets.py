#!/usr/bin/env python3
"""
Script to shrink datasets to approximately 5 MB by:
1. Keeping only a small subset of images per class
2. Preserving original image formats (no conversion or compression)
3. Removing all other images
"""

import os
import random

# Configuration
TARGET_SIZE_MB = 1000  # 1 GB

def get_dir_size(path):
    """Get directory size in MB"""
    total = 0
    for dirpath, dirnames, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return total / (1024 * 1024)

def get_file_size_mb(filepath):
    """Get file size in MB"""
    return os.path.getsize(filepath) / (1024 * 1024)

def shrink_dataset(dataset_path, target_size_mb):
    """Shrink a dataset by keeping only a subset of images per class"""
    print(f"\nProcessing: {dataset_path}")
    
    # Get all class directories
    classes = [d for d in os.listdir(dataset_path) 
               if os.path.isdir(os.path.join(dataset_path, d)) and not d.startswith('.')]
    classes.sort()
    
    print(f"Found {len(classes)} classes: {classes}")
    
    # First pass: collect all images and their sizes
    class_images = {}
    for class_name in classes:
        class_dir = os.path.join(dataset_path, class_name)
        image_files = []
        for ext in ['.tiff', '.tif', '.jpg', '.jpeg', '.png']:
            for f in os.listdir(class_dir):
                if f.lower().endswith(ext):
                    img_path = os.path.join(class_dir, f)
                    size_mb = get_file_size_mb(img_path)
                    image_files.append((f, size_mb))
        class_images[class_name] = image_files
    
    # Calculate how many images per class we can keep
    # Always keep at least 1 per class, then increase if we have room
    images_per_class = 1  # Minimum: 1 image per class
    total_size = 0
    max_images_per_class = max(len(imgs) for imgs in class_images.values()) if class_images.values() else 1
    
    # Try increasing number of images until we exceed target
    # Start from 1 to ensure we always keep at least 1 per class
    for test_count in range(1, max_images_per_class + 1):
        test_size = 0
        for class_name in classes:
            if class_images[class_name]:
                # Sort by size (smallest first) to maximize number of images
                sorted_images = sorted(class_images[class_name], key=lambda x: x[1])
                for i in range(min(test_count, len(sorted_images))):
                    test_size += sorted_images[i][1]
        
        if test_size <= target_size_mb * 0.95:  # 95% of target to leave some buffer
            images_per_class = test_count
            total_size = test_size
        else:
            break  # Stop here, images_per_class will be the last valid count (at least 1)
    
    print(f"\nKeeping {images_per_class} images per class (estimated size: {total_size:.2f} MB)")
    
    total_kept = 0
    total_deleted = 0
    
    random.seed(42)  # For reproducibility
    
    for class_name in classes:
        class_dir = os.path.join(dataset_path, class_name)
        image_files = class_images[class_name]
        
        if not image_files:
            continue
        
        print(f"\n  Class: {class_name} ({len(image_files)} images)")
        
        # Sort by size (smallest first) to maximize number of images we can keep
        sorted_images = sorted(image_files, key=lambda x: x[1])
        
        # Select images to keep (prefer smaller ones)
        images_to_keep = [img[0] for img in sorted_images[:images_per_class]]
        
        # Process each image
        for img_file, img_size in image_files:
            img_path = os.path.join(class_dir, img_file)
            
            if img_file in images_to_keep:
                # Keep this image (preserve original format)
                total_kept += 1
                print(f"    Kept: {img_file} ({img_size:.3f} MB)")
            else:
                # Delete this image
                try:
                    os.remove(img_path)
                    total_deleted += 1
                except Exception as e:
                    print(f"    Error deleting {img_file}: {e}")
    
    print(f"\n  Summary: Kept {total_kept} images, Deleted {total_deleted} images")

def main():
    datasets_dir = "datasets"
    
    print("=" * 60)
    print("Dataset Shrinking Script")
    print(f"Target size: {TARGET_SIZE_MB} MB")
    print("Preserving original image formats (no conversion)")
    print("=" * 60)
    
    # Get initial size
    initial_size = get_dir_size(datasets_dir)
    print(f"\nInitial dataset size: {initial_size:.2f} MB")
    
    # Calculate target size per dataset (split proportionally by current size)
    aml_path = os.path.join(datasets_dir, "aml")
    kaggle_path = os.path.join(datasets_dir, "blood-cell-images-for-cancer-detection")
    
    aml_size = get_dir_size(aml_path) if os.path.exists(aml_path) else 0
    kaggle_size = get_dir_size(kaggle_path) if os.path.exists(kaggle_path) else 0
    total_current = aml_size + kaggle_size
    
    if total_current > 0:
        aml_target = (aml_size / total_current) * TARGET_SIZE_MB if aml_size > 0 else 0
        kaggle_target = (kaggle_size / total_current) * TARGET_SIZE_MB if kaggle_size > 0 else 0
    else:
        aml_target = TARGET_SIZE_MB / 2
        kaggle_target = TARGET_SIZE_MB / 2
    
    # Process each dataset
    if os.path.exists(aml_path):
        print(f"\nTarget size for AML dataset: {aml_target:.2f} MB")
        shrink_dataset(aml_path, aml_target)
    
    if os.path.exists(kaggle_path):
        print(f"\nTarget size for Kaggle dataset: {kaggle_target:.2f} MB")
        shrink_dataset(kaggle_path, kaggle_target)
    
    # Get final size
    final_size = get_dir_size(datasets_dir)
    print("\n" + "=" * 60)
    print(f"Final dataset size: {final_size:.2f} MB")
    print(f"Reduction: {initial_size - final_size:.2f} MB ({(1 - final_size/initial_size)*100:.2f}%)")
    print("=" * 60)
    
    if final_size > TARGET_SIZE_MB * 1.1:  # 10% tolerance
        print(f"\nWarning: Final size ({final_size:.2f} MB) exceeds target ({TARGET_SIZE_MB} MB)")
    elif final_size <= TARGET_SIZE_MB:
        print(f"\nSuccess: Final size ({final_size:.2f} MB) is within target ({TARGET_SIZE_MB} MB)")

if __name__ == "__main__":
    main()
