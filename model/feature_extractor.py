import numpy as np
from cnn_model import build_cnn

def extract_features(images):
    cnn = build_cnn()
    features = cnn.predict(images)
    return features
