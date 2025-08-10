import os
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_dataset(dataset_path, dataset_name):
    """
    Analyze a dataset to count images per class and per batch
    """
    print(f"\n{'='*60}")
    print(f"ANALYZING: {dataset_name}")
    print(f"{'='*60}")
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"Dataset path not found: {dataset_path}")
        return None, None
    
    # Initialize counters
    class_counts = defaultdict(int)
    batch_counts = defaultdict(int)
    batch_class_counts = defaultdict(lambda: defaultdict(int))
    
    # Get all batch directories
    batch_dirs = [d for d in os.listdir(dataset_path) if d.startswith('batch_')]
    batch_dirs.sort(key=lambda x: int(x.split('_')[1]))  # Sort by batch number
    
    print(f"Found {len(batch_dirs)} batch directories")
    
    # Count images in each batch
    for batch_dir in batch_dirs:
        batch_num = int(batch_dir.split('_')[1])
        batch_path = os.path.join(dataset_path, batch_dir)
        
        if os.path.isdir(batch_path):
            # Count PNG files in this batch
            png_files = [f for f in os.listdir(batch_path) if f.endswith('.png')]
            batch_counts[batch_num] = len(png_files)
            
            print(f"\n{batch_dir}: {len(png_files)} images")
            
            # Count images per class in this batch
            for png_file in png_files:
                # Parse filename: b{batch}_{number}_{class}.png
                try:
                    parts = png_file.replace('.png', '').split('_')
                    if len(parts) == 3:
                        class_num = int(parts[2])
                        class_counts[class_num] += 1
                        batch_class_counts[batch_num][class_num] += 1
                except (ValueError, IndexError):
                    print(f"  Warning: Could not parse filename: {png_file}")
    
    return class_counts, batch_counts, batch_class_counts

def print_summary(class_counts, batch_counts, batch_class_counts, dataset_name):
    """
    Print detailed summary of the dataset analysis
    """
    print(f"\n{'='*60}")
    print(f"SUMMARY FOR {dataset_name}")
    print(f"{'='*60}")
    
    # Class distribution
    print(f"\n📊 CLASS DISTRIBUTION:")
    print("-" * 30)
    total_images = sum(class_counts.values())
    for class_num in sorted(class_counts.keys()):
        count = class_counts[class_num]
        percentage = (count / total_images) * 100
        print(f"  Class {class_num}: {count:4d} images ({percentage:5.1f}%)")
    print(f"  {'Total':>10}: {total_images:4d} images")
    
    # Batch distribution
    print(f"\n📁 BATCH DISTRIBUTION:")
    print("-" * 30)
    for batch_num in sorted(batch_counts.keys()):
        count = batch_counts[batch_num]
        print(f"  {f'batch_{batch_num}':>10}: {count:4d} images")
    
    # Detailed batch-class breakdown
    print(f"\n🔍 DETAILED BATCH-CLASS BREAKDOWN:")
    print("-" * 50)
    print("Batch    ", end="")
    for class_num in sorted(class_counts.keys()):
        print(f"Class{class_num:>6}", end="")
    print("  Total")
    print("-" * 50)
    
    for batch_num in sorted(batch_counts.keys()):
        print(f"batch_{batch_num:2d}  ", end="")
        batch_total = 0
        for class_num in sorted(class_counts.keys()):
            count = batch_class_counts[batch_num][class_num]
            batch_total += count
            print(f"{count:>8}", end="")
        print(f"  {batch_total:>5}")
    
    return total_images

def compare_datasets(original_stats, randomized_stats):
    """
    Compare the original and randomized datasets
    """
    print(f"\n{'='*60}")
    print("DATASET COMPARISON")
    print(f"{'='*60}")
    
    if original_stats and randomized_stats:
        orig_total, rand_total = original_stats[0], randomized_stats[0]
        print(f"\n📈 COMPARISON SUMMARY:")
        print(f"  Original dataset total: {orig_total:,} images")
        print(f"  Randomized dataset total: {rand_total:,} images")
        print(f"  Difference: {abs(orig_total - rand_total)} images")
        
        if orig_total == rand_total:
            print("  ✅ Both datasets have the same number of images")
        else:
            print("  ⚠️  Dataset counts differ - check for missing files")

def main():
    """
    Main function to analyze both datasets
    """
    print("🔍 DATASET ANALYZER")
    print("Analyzing original and randomized datasets...")
    
    # Analyze original dataset
    original_stats = analyze_dataset('./dataset', 'ORIGINAL DATASET')
    if original_stats:
        orig_total = print_summary(*original_stats, 'ORIGINAL DATASET')
    else:
        orig_total = 0
    
    # Analyze randomized dataset
    randomized_stats = analyze_dataset('./randomise_dataset', 'RANDOMIZED DATASET')
    if randomized_stats:
        rand_total = print_summary(*randomized_stats, 'RANDOMIZED DATASET')
    else:
        rand_total = 0
    
    # Compare datasets
    compare_datasets((orig_total,), (rand_total,))
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
