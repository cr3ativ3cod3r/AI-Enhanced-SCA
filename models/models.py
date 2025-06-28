import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn(input_shape=(700, 1), num_classes=256):
    model = models.Sequential()

    filters = [64, 128, 256, 512, 512]

    model.add(layers.Input(shape=input_shape))

    for f in filters:
        model.add(layers.Conv1D(filters=f, kernel_size=11, padding='same', activation='relu'))
        model.add(layers.AveragePooling1D())

    model.add(layers.Flatten())
    model.add(layers.Dense(4096, activation='relu'))
    model.add(layers.Dense(4096, activation='relu'))
    model.add(layers.Dense(num_classes, activation='softmax'))  # Change if regression

    return model

def build_mlp(input_length=700, num_classes=256):
    model = models.Sequential()

   
    model.add(layers.Input(shape=(input_length,)))
    
    
    model.add(layers.Dense(200, activation='relu'))
    model.add(layers.Dense(200, activation='relu'))
    model.add(layers.Dense(200, activation='relu'))

    
    model.add(layers.Dense(num_classes, activation='softmax'))

    return model