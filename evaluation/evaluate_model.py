import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Paths
TEST_PATH = r"C:\Users\maliy\OneDrive\Documents\New folder\DR_Project\dataset\classes\test"
MODEL_PATH = r"C:\Users\maliy\OneDrive\Documents\New folder\DR_Project\model\hybrid_cnn_mlp.h5"

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Data Generator
test_gen = ImageDataGenerator(rescale=1./255)

test_data = test_gen.flow_from_directory(
    TEST_PATH,
    target_size=(224,224),
    batch_size=16,
    class_mode='categorical',
    shuffle=False
)

# Predictions
predictions = model.predict(test_data)
y_pred = np.argmax(predictions, axis=1)
y_true = test_data.classes

# Metrics
print("\n📊 Classification Report:\n")
print(classification_report(y_true, y_pred))

print("\n📉 Confusion Matrix:\n")
print(confusion_matrix(y_true, y_pred))

# Accuracy
loss, acc = model.evaluate(test_data)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")

# Plot training curves (optional if history saved separately)
