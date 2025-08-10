import os
import shutil
import random
import pandas as pd
from collections import defaultdict
import numpy as np

def randomize_dataset():
    """
    Randomize the dataset by redistributing images across batches
    while maintaining balanced class representation in each batch
    Images keep their original filenames, only batch locations change
    """
    
    # Paths
    source_dataset = './dataset'
    target_dataset = './randomise_dataset'
    csv_file = './image_data.csv'
    
    # Create target directory if it doesn't exist
    if os.path.exists(target_dataset):
        shutil.rmtree(target_dataset)
    os.makedirs(target_dataset)
    
    # Read the CSV file
    print("Reading CSV file...")
    df = pd.read_csv(csv_file)
    print(f"CSV contains {len(df)} rows")
    
    # First, let's scan the actual files in the dataset to get accurate counts
    print("\nScanning actual files in dataset...")
    actual_files = defaultdict(list)
    total_actual_files = 0
    
    for batch_dir in sorted([d for d in os.listdir(source_dataset) if d.startswith('batch_')]):
        batch_num = int(batch_dir.split('_')[1])
        batch_path = os.path.join(source_dataset, batch_dir)
        
        if os.path.isdir(batch_path):
            png_files = [f for f in os.listdir(batch_path) if f.endswith('.png')]
            total_actual_files += len(png_files)
            
            for png_file in png_files:
                try:
                    # Parse filename: b{batch}_{number}_{class}.png
                    parts = png_file.replace('.png', '').split('_')
                    if len(parts) == 3:
                        file_batch = int(parts[0][1:])  # Remove 'b' and convert to int
                        number = int(parts[1])
                        class_num = int(parts[2])
                        
                        actual_files[class_num].append({
                            'source_path': os.path.join(batch_path, png_file),
                            'original_filename': png_file,
                            'batch_num': file_batch,
                            'number': number,
                            'class_num': class_num
                        })
                except (ValueError, IndexError) as e:
                    print(f"Warning: Could not parse filename {png_file}: {e}")
    
    print(f"Found {total_actual_files} actual PNG files in dataset")
    print(f"Found images for {len(actual_files)} classes:")
    for class_num in sorted(actual_files.keys()):
        print(f"  Class {class_num}: {len(actual_files[class_num])} images")
    
    # Calculate target images per batch per class
    num_batches = 18
    target_per_batch_per_class = {}
    
    for class_num, images in actual_files.items():
        total_images = len(images)
        base_per_batch = total_images // num_batches
        remainder = total_images % num_batches
        
        # Distribute remainder across first few batches
        for batch_idx in range(num_batches):
            if batch_idx < remainder:
                target_per_batch_per_class[(class_num, batch_idx)] = base_per_batch + 1
            else:
                target_per_batch_per_class[(class_num, batch_idx)] = base_per_batch
    
    # Create batch directories
    for batch_idx in range(num_batches):
        batch_dir = os.path.join(target_dataset, f"batch_{batch_idx}")
        os.makedirs(batch_dir, exist_ok=True)
    
    # Randomly distribute images
    print("\nRandomizing dataset...")
    batch_stats = defaultdict(lambda: defaultdict(int))
    new_batch_assignments = []  # Store new batch assignments for CSV
    copied_files = 0
    
    for class_num, images in actual_files.items():
        # Shuffle images for this class
        random.shuffle(images)
        
        # Distribute to batches
        image_idx = 0
        for batch_idx in range(num_batches):
            target_count = target_per_batch_per_class[(class_num, batch_idx)]
            
            for _ in range(target_count):
                if image_idx >= len(images):
                    break
                    
                image_info = images[image_idx]
                source_path = image_info['source_path']
                original_filename = image_info['original_filename']
                
                # Keep the original filename, just copy to new batch location
                target_path = os.path.join(target_dataset, f"batch_{batch_idx}", original_filename)
                
                try:
                    # Copy the image with original filename
                    shutil.copy2(source_path, target_path)
                    copied_files += 1
                    
                    # Store new batch assignment for CSV
                    new_batch_assignments.append({
                        'sl_no': len(new_batch_assignments) + 1,
                        'batch_number': batch_idx,  # New batch number
                        'number': image_info['number'],
                        'class_number': image_info['class_num']
                    })
                    
                    batch_stats[batch_idx][class_num] += 1
                    image_idx += 1
                    
                except Exception as e:
                    print(f"Error copying {source_path}: {e}")
    
    print(f"\nSuccessfully copied {copied_files} files")
    
    # Print statistics
    print("\nRandomization complete! Dataset statistics:")
    print("=" * 50)
    
    for batch_idx in range(num_batches):
        print(f"\nBatch {batch_idx}:")
        total_in_batch = sum(batch_stats[batch_idx].values())
        print(f"  Total images: {total_in_batch}")
        
        for class_num in sorted(batch_stats[batch_idx].keys()):
            count = batch_stats[batch_idx][class_num]
            print(f"    Class {class_num}: {count} images")
    
    # Create a new CSV for the randomized dataset with updated batch assignments
    print("\nCreating new CSV with updated batch assignments...")
    new_df = pd.DataFrame(new_batch_assignments)
    new_csv_path = os.path.join(target_dataset, 'randomized_dataset.csv')
    new_df.to_csv(new_csv_path, index=False)
    print(f"New CSV saved to: {new_csv_path}")
    
    # Create a summary CSV for the randomized dataset
    print("\nCreating summary CSV...")
    summary_data = []
    for batch_idx in range(num_batches):
        for class_num in sorted(batch_stats[batch_idx].keys()):
            count = batch_stats[batch_idx][class_num]
            summary_data.append({
                'batch_number': batch_idx,
                'class_number': class_num,
                'image_count': count
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_csv_path = os.path.join(target_dataset, 'randomized_summary.csv')
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"Summary saved to: {summary_csv_path}")
    
    print(f"\nRandomized dataset created in: {target_dataset}")
    print("Original dataset remains unchanged.")
    print("Image filenames remain the same, only batch locations have changed.")
    print(f"New CSV with updated batch assignments: {new_csv_path}")
    print(f"Total files copied: {copied_files}")
    print(f"Expected total: {total_actual_files}")

if __name__ == "__main__":
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    randomize_dataset()
