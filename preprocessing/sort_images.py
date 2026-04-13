import os
import pandas as pd
import shutil

# Paths
csv_path = "../dataset/train_1.csv"
image_folder = "../dataset/train_images"
output_base = "../dataset/classes"

# Label mapping
label_map = {
    0: "No_DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative"
}

# Read CSV
df = pd.read_csv(csv_path)

# Create class folders
for folder in label_map.values():
    os.makedirs(os.path.join(output_base, folder), exist_ok=True)

# Sort images
for index, row in df.iterrows():
    img_name = row['id_code'] + ".png"
    label = row['diagnosis']
    src = os.path.join(image_folder, img_name)
    dst = os.path.join(output_base, label_map[label], img_name)
    
    if os.path.exists(src):
        shutil.copy(src, dst)

print("✅ Images sorted into class folders successfully!")
