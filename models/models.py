import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn(input_length=700, num_classes=256):
    model = models.Sequential()

    # Input layer
    model.add(layers.Input(shape=(input_length, 1)))

    # Block 1
    model.add(layers.Conv1D(64, kernel_size=11, activation='relu', padding='same'))
    model.add(layers.MaxPooling1D(pool_size=2))

    # Block 2
    model.add(layers.Conv1D(128, kernel_size=11, activation='relu', padding='same'))
    model.add(layers.MaxPooling1D(pool_size=2))

    # Block 3
    model.add(layers.Conv1D(256, kernel_size=11, activation='relu', padding='same'))
    model.add(layers.MaxPooling1D(pool_size=2))

    # Block 4
    model.add(layers.Conv1D(512, kernel_size=11, activation='relu', padding='same'))
    model.add(layers.MaxPooling1D(pool_size=2))

    # Flatten
    model.add(layers.Flatten())

    # Fully connected layers
    model.add(layers.Dense(4096, activation='relu'))
    model.add(layers.Dense(4096, activation='relu'))

    # Output layer
    model.add(layers.Dense(num_classes, activation='softmax'))

    return model

def build_mlp(input_length=700, num_classes=256):
    model = models.Sequential()

   
    model.add(layers.Input(shape=(input_length,)))
    
    
    model.add(layers.Dense(200, activation='relu'))
    model.add(layers.Dense(200, activation='relu'))
    model.add(layers.Dense(200, activation='relu'))

    
    model.add(layers.Dense(num_classes, activation='softmax'))

    return model