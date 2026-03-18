import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical
import numpy as np
import random

# Load Fashion-MNIST
fashion_mnist = tf.keras.datasets.fashion_mnist
(x_train, train_labels), (x_test, test_labels) = fashion_mnist.load_data()

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# Reshape for CNN
#x_train = x_train.reshape(-1,28,28,1)
#x_test = x_test.reshape(-1,28,28,1)

# One-hot encode labels
train_labels_cat = to_categorical(train_labels, 10)
test_labels_cat = to_categorical(test_labels, 10)

# Class names
class_names = ['T-shirt','Trouser','Pullover','Dress','Coat',
               'Sandal','Shirt','Sneaker','Bag','Ankle boot']

# CNN Model
"""
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.25),
    Dense(10, activation='softmax')
 ])
 
 model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()
"""


model = Sequential([
    Input(shape=(28,28)),
    Flatten(),
    Dense(128, activation="relu"),
    Dense(10, activation="softmax")
])
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])
model.fit(x_train, train_labels, epochs=10)
# Train model
# model.fit(x_train, train_labels_cat, epochs=5, batch_size=64, validation_split=0.1)

# Evaluate
test_loss, test_acc = model.evaluate(x_test, test_labels)
#test_loss, test_acc = model.evaluate(x_test, test_labels_cat)
print(f"Test Accuracy: {test_acc*100:.2f}%")

# Save model
model.save("models/category_model.keras")
print("Model saved as fcategory_model.keras")