import os
import pandas as pd
import shutil

BASE = r"C:\Users\maliy\OneDrive\Documents\New folder\DR_Project\dataset"

splits = {
    "train": ("train_1.csv", r"train_images\train_images"),
    "val": ("valid.csv", r"val_images\val_images"),
    "test": ("test.csv", r"test_images\test_images")
}

label_map = {
    0: "No_DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative"
}

extensions = [".png", ".jpg", ".jpeg"]

out_base = os.path.join(BASE, "classes")

def find_image(folder, img_id):
    for ext in extensions:
        path = os.path.join(folder, img_id + ext)
        if os.path.exists(path):
            return path
    return None

for split, (csv_file, img_folder) in splits.items():
    csv_path = os.path.join(BASE, csv_file)
    img_path = os.path.join(BASE, img_folder)

    print(f"\nProcessing {split}...")
    print("CSV:", csv_path)
    print("Images:", img_path)

    df = pd.read_csv(csv_path)

    for cls in label_map.values():
        os.makedirs(os.path.join(out_base, split, cls), exist_ok=True)

    count = 0
    missing = 0

    for _, row in df.iterrows():
        img_id = str(row["id_code"])
        label = int(row["diagnosis"])

        src = find_image(img_path, img_id)

        if src:
            img_name = os.path.basename(src)
            dst = os.path.join(out_base, split, label_map[label], img_name)
            shutil.copy(src, dst)
            count += 1
        else:
            missing += 1

    print(f"✅ {split}: {count} images copied")
    print(f"⚠️ {split}: {missing} images missing")

print("\n🎉 DATASET FIXED AND LABELED SUCCESSFULLY")
