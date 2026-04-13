import os

DATASET_PATH = r"C:\Users\maliy\OneDrive\Documents\New folder\DR_Project\dataset"

print("\n📂 Files inside dataset folder:\n")
for file in os.listdir(DATASET_PATH):
    print(file)
