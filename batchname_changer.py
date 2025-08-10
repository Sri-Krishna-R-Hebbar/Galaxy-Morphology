import os

# Path to the main dataset folder
dataset_path = r'./dataset'  # Change this to your actual path

# Loop through batches from 0 to 17
for i in range(18):
    batch_folder = os.path.join(dataset_path, f"batch_{i}")
    
    if not os.path.isdir(batch_folder):
        print(f"Batch folder not found: {batch_folder}")
        continue

    for filename in os.listdir(batch_folder):
        file_path = os.path.join(batch_folder, filename)

        if os.path.isfile(file_path):
            # Skip already renamed files
            if filename.startswith(f"b{i}_"):
                continue

            new_filename = f"b{i}_{filename}"
            new_file_path = os.path.join(batch_folder, new_filename)

            # Rename the file
            os.rename(file_path, new_file_path)
            print(f"Renamed: {file_path} -> {new_file_path}")
