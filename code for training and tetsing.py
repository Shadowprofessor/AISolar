import os
import shutil
import random
from pathlib import Path

# Base path where your folders (Dusty, Clean, etc.) are located
base_dir = r"C:\Users\Dell\OneDrive\Documents\sachit\Grp8 ET201WEB\solar1\Faulty_solar_panel"

train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

# Create train/val directories if not exist
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

# Split ratio
split_ratio = 0.8

# Valid image extensions
valid_exts = ('.jpg', '.jpeg', '.png', '.bmp')

# Loop through each class folder
for class_name in os.listdir(base_dir):
    class_path = os.path.join(base_dir, class_name)
    
    # Skip non-directories (like 'train' or 'val')
    if not os.path.isdir(class_path):
        continue
    if class_name in ["train", "val"]:
        continue

    images = [img for img in os.listdir(class_path) if img.lower().endswith(valid_exts)]
    if len(images) == 0:
        print(f"⚠️ No images found in: {class_name}")
        continue

    random.shuffle(images)
    split_point = int(len(images) * split_ratio)

    train_imgs = images[:split_point]
    val_imgs = images[split_point:]

    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

    for img in train_imgs:
        shutil.copy(os.path.join(class_path, img), os.path.join(train_dir, class_name, img))
    for img in val_imgs:
        shutil.copy(os.path.join(class_path, img), os.path.join(val_dir, class_name, img))

    print(f"✅ {class_name}: {len(train_imgs)} train, {len(val_imgs)} val images")

print("\n🎉 Dataset split completed successfully!")
