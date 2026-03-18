import cv2
import numpy as np


def convert_to_mnist_format(uploaded_image):
    # 1. Load image in grayscale
    img = np.array(uploaded_image.convert('L'))
    if img is None:
        return

    # 2. Maintain aspect ratio: get dimensions
    h, w = img.shape[:2]

    # 3. Determine resizing ratio (longest side = 28)
    if h > w:
        new_h = 28
        new_w = int(w * (28 / h))
    else:
        new_w = 28
        new_h = int(h * (28 / w))

    # Resize using anti-aliasing (area interpolation for shrinking)
    resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 4. Pad with black pixels (0) to 28x28
    padded_img = np.zeros((28, 28), dtype=np.uint8)

    # Center the image
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    padded_img[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_img
    return padded_img

