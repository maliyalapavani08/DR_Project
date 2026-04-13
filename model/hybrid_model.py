import sys
import os

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout
from model.cnn_model import build_cnn


def build_hybrid_model(input_shape=(224,224,3), num_classes=5):
    cnn = build_cnn(input_shape)

    x = cnn.output  # feature vector

    # MLP layers
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)

    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)

    x = Dense(128, activation='relu')(x)

    output = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=cnn.input, outputs=output)

    return model
