import os
import shutil
from pathlib import Path

# Class mapping from filename patterns
class_mapping = {
    'gg': 'glioma_tumor',
    'm': 'meningioma_tumor',
    'm1': 'meningioma_tumor',
    'm2': 'meningioma_tumor',
    'm3': 'meningioma_tumor',
    'p': 'pituitary_tumor',
    'image': 'no_tumor',
}

def classify_image(filename):
    name_lower = filename.lower()
    for key in class_mapping:
        if key in name_lower:
            return class_mapping[key]
    return 'no_tumor'  # default

# Organize train
source_dir = 'Dataset/train/train'
target_dir = 'Dataset/train'
os.makedirs(target_dir, exist_ok=True)

for class_name in ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']:
    os.makedirs(os.path.join(target_dir, class_name), exist_ok=True)

count = 0
for filename in os.listdir(source_dir):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        class_dir = classify_image(filename)
        src = os.path.join(source_dir, filename)
        dst = os.path.join(target_dir, class_dir, filename)
        shutil.move(src, dst)
        count += 1
        print(f'Moved {filename} to {class_dir}')

print(f'Organized {count} images.')

# Organize test similarly
source_test_dir = 'Dataset/test/test'
target_test_dir = 'Dataset/test'
os.makedirs(target_test_dir, exist_ok=True)

for class_name in ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']:
    os.makedirs(os.path.join(target_test_dir, class_name), exist_ok=True)

count_test = 0
for filename in os.listdir(source_test_dir):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        class_dir = classify_image(filename)
        src = os.path.join(source_test_dir, filename)
        dst = os.path.join(target_test_dir, class_dir, filename)
        shutil.move(src, dst)
        count_test += 1
        print(f'Moved test {filename} to {class_dir}')

print(f'Test: Organized {count_test} images.')
