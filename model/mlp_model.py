from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

def build_mlp(input_dim, num_classes=5):
    model = Sequential()

    # Input layer
    model.add(Dense(512, activation='relu', input_dim=input_dim))
    model.add(Dropout(0.3))

    # Hidden layer 1
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.3))

    # Hidden layer 2
    model.add(Dense(128, activation='relu'))

    # Output layer
    model.add(Dense(num_classes, activation='softmax'))

    return model
