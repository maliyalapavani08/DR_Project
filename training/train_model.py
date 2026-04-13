import sys
import os

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from model.hybrid_model import build_hybrid_model

# Paths
TRAIN_PATH = r"C:\Users\maliy\OneDrive\Documents\New folder\DR_Project\dataset\classes\train"
VAL_PATH   = r"C:\Users\maliy\OneDrive\Documents\New folder\DR_Project\dataset\classes\val"

# Image settings
IMG_SIZE = (224,224)
BATCH_SIZE = 16
EPOCHS = 30

# Data Generators
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    horizontal_flip=True
)

val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_data = val_gen.flow_from_directory(
    VAL_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# Build Model
model = build_hybrid_model(input_shape=(224,224,3), num_classes=5)

# Compile Model
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train Model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# Save Model
model.save(r"C:\Users\maliy\OneDrive\Documents\New folder\DR_Project\model\hybrid_cnn_mlp.h5")


print("✅ Model training completed and saved!")

