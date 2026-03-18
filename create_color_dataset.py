import tensorflow as tf
import numpy as np
import random

# Load dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

colors = [
    (255, 0, 0),  # red
    (0, 255, 0),  # green
    (0, 0, 255),  # blue
    (255, 255, 0),  # yellow
    (0, 0, 0),  # black
    (255, 255, 255)  # white
]


def colorize(images):
    color_images = []
    color_labels = []

    for img in images:
        c = random.randint(0, len(colors) - 1)
        r, g, b = colors[c]

        rgb = np.stack([img * r / 255, img * g / 255, img * b / 255], axis=-1)
        color_images.append(rgb)
        color_labels.append(c)

    return np.array(color_images), np.array(color_labels)


x_train_color, y_train_color = colorize(x_train)
x_test_color, y_test_color = colorize(x_test)

np.save("data/x_train_color.npy", x_train_color)
np.save("data/y_train_color.npy", y_train_color)
np.save("data/x_test_color.npy", x_test_color)
np.save("data/y_test_color.npy", y_test_color)

print("Color dataset created")