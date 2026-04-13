import os
import pandas as pd
import shutil

# ===== BASE PATH =====
BASE_PATH = r"C:\Users\maliy\OneDrive\Documents\New folder\DR_Project"

# ===== DATASET PATH =====
DATASET_PATH = os.path.join(BASE_PATH, "dataset")

train_csv = os.path.join(DATASET_PATH, "train_1.csv")
val_csv   = os.path.join(DATASET_PATH, "valid.csv")
test_csv  = os.path.join(DATASET_PATH, "test.csv")

train_images = os.path.join(DATASET_PATH, "train_images")
val_images   = os.path.join(DATASET_PATH, "val_images")
test_images  = os.path.join(DATASET_PATH, "test_images")

output_base = os.path.join(DATASET_PATH, "classes")

label_map = {
    0: "No_DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative"
}

def process_split(csv_path, image_folder, split_name):
    df = pd.read_csv(csv_path)

    for cls in label_map.values():
        os.makedirs(os.path.join(output_base, split_name, cls), exist_ok=True)

    for _, row in df.iterrows():
        img_name = str(row['id_code']) + ".png"
        label = int(row['diagnosis'])

        src = os.path.join(image_folder, img_name)
        dst = os.path.join(output_base, split_name, label_map[label], img_name)

        if os.path.exists(src):
            shutil.copy(src, dst)

    print(f"✅ {split_name} labeled successfully!")

process_split(train_csv, train_images, "train")
process_split(val_csv, val_images, "val")
process_split(test_csv, test_images, "test")

print("\n🎉 ALL DATA LABELED SUCCESSFULLY")
