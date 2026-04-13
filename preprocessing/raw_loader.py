import cv2
import os

def load_images(folder):
    images = []
    names = []

    for img_name in os.listdir(folder):
        path = os.path.join(folder, img_name)
        img = cv2.imread(path)

        if img is not None:
            images.append(img)
            names.append(img_name)

    return images, names
