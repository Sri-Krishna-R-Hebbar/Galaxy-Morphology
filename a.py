import h5py
import numpy as np
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

with h5py.File("./Galaxy10_DECals.h5", "r") as f:
    images = np.array(f['images'])
    labels = np.array(f['ans'])

# Convert to one-hot and float32
labels = to_categorical(labels, 10).astype(np.float32)
images = images.astype(np.float32)

# OPTIONAL: Use a subset if system is slow
images = images[:17736]
labels = labels[:17736]

# Display dataset information
print("=" * 50)
print("GALAXY10 DECALS DATASET INFORMATION")
print("=" * 50)
print(f"Total images: {len(images)}")
print(f"Image shape: {images.shape}")
print(f"Labels shape: {labels.shape}")
print(f"Number of classes: {labels.shape[1]}")

# Show class distribution
original_labels = np.argmax(labels, axis=1)
unique, counts = np.unique(original_labels, return_counts=True)
print(f"\nClass distribution:")
for i, (class_id, count) in enumerate(zip(unique, counts)):
    print(f"Class {class_id}: {count} images ({count/len(images)*100:.1f}%)")

# Class name mapping for Galaxy10
label_map = {
    0: "Disturbed",
    1: "Merging", 
    2: "Round Smooth",
    3: "In-between Round",
    4: "Cigar Shaped",
    5: "Barred Spiral",
    6: "Unbarred Tight Spiral",
    7: "Unbarred Loose Spiral",
    8: "Edge-on w/o Bulge",
    9: "Edge-on w/ Bulge"
}

# Convert one-hot labels to class indices
class_indices = np.argmax(labels, axis=1)

# Collect one image index per class (if available)
example_indices = []
available_classes = []

for class_id in range(10):
    indices = np.where(class_indices == class_id)[0]
    if len(indices) > 0:
        example_indices.append(indices[0])
        available_classes.append(class_id)

# Plot images for available classes
plt.figure(figsize=(15, 10))
for i, idx in enumerate(example_indices):
    class_id = available_classes[i]
    plt.subplot(2, 5, i + 1)
    plt.imshow(images[idx].astype(np.uint8))
    plt.title(f"Class {class_id}: {label_map[class_id]}")
    plt.axis("off")

plt.tight_layout()
plt.show()
