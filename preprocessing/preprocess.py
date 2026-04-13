import cv2
import numpy as np

def remove_noise(image):
    return cv2.GaussianBlur(image, (5,5), 0)

def enhance_contrast(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)

    enhanced = cv2.merge((cl,a,b))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    return enhanced

def resize(image, size=(224,224)):
    return cv2.resize(image, size)

def normalize(image):
    return image / 255.0

def full_preprocess(image):
    image = remove_noise(image)
    image = enhance_contrast(image)
    image = resize(image)
    image = normalize(image)
    return image
