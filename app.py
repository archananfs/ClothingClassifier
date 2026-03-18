
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model


category_model = load_model("models/category_model.keras")
color_model = load_model("models/color_model.keras")

class_names = ['T-shirt','Trouser','Pullover','Dress','Coat',
               'Sandal','Shirt','Sneaker','Bag','Ankle boot']

color_names = ['Red','Green','Blue','Yellow','Black','White']

st.title("Wardrobe Classifier")

file = st.file_uploader("Upload Clothing Image", type=['png','jpg','jpeg'])

if file:
    img = Image.open(file)

    # CATEGORY MODEL INPUT (grayscale)
    gray = ImageOps.fit(img.convert('L'), (28,28))
    gray_arr = np.array(gray).reshape(1,28,28,1)/255.0

    # COLOR MODEL INPUT (RGB)
    rgb = ImageOps.fit(img.convert('RGB'), (28,28))
    rgb_arr = np.array(rgb).reshape(1,28,28,3)/255.0

    cat_pred = category_model.predict(gray_arr)
    col_pred = color_model.predict(rgb_arr)

    category = class_names[np.argmax(cat_pred)]
    color = color_names[np.argmax(col_pred)]

    confidence = np.max(cat_pred) * 100
    st.success(f"Predicted: {color} {category}")
    st.info(f"Confidence: {confidence:.2f}%")
    top3 = cat_pred[0].argsort()[-3:][::-1]

    for i in top3:
        st.write(f"{class_names[i]} : {cat_pred[0][i] * 100:.2f}%")

    st.image(img, caption="Uploaded Image")
    st.success(f"Predicted: {color} {category}")
    print("color: ", color)
    print("category: ", category)



