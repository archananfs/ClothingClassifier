
import streamlit as st
import numpy as np
import cv2
import time
import base64
import plotly.graph_objects as go
from PIL import Image
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

from change_image_format import convert_to_mnist_format

# ---------------- PAGE CONFIG ----------------
st.set_page_config(layout="wide")

# ---------------- HEADER BANNER ----------------
def header_banner(img_file):
    with open(img_file, "rb") as f:
        data = base64.b64encode(f.read()).decode()

    st.markdown(f"""
    <style>
    .header {{
        background-image:url("data:image/jpg;base64,{data}");
        height:260px;
        background-size:cover;
        background-position:center;
        border-radius:0 0 25px 25px;
        margin-bottom:20px;
    }}
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="header"></div>', unsafe_allow_html=True)

header_banner("bg.png")

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Controls")

theme = st.sidebar.selectbox("Theme", ["Light","Dark"])
confidence_threshold = st.sidebar.slider("Confidence Threshold",0.0,1.0,0.3)
show_chart = st.sidebar.checkbox("Show Top-3 Chart",True)

st.sidebar.title("👗 Styling Panel")
top = st.sidebar.selectbox("Top Wear",["T-shirt","Shirt","Pullover","Coat"])
bottom = st.sidebar.selectbox("Bottom Wear",["Trouser","Jeans","Skirt"])
shoe = st.sidebar.selectbox("Footwear",["Sneaker","Sandal","Boot"])

if st.sidebar.button("Generate Outfit"):
    st.sidebar.success(f"{top} + {bottom} + {shoe}")

# ---------------- THEME BG ----------------
if theme == "Light":
    st.markdown("<style>body{background:#f5f7fb}</style>", unsafe_allow_html=True)
else:
    st.markdown("<style>body{background:#0e1117;color:white}</style>", unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------
category_model = load_model("models/category_model.keras")
color_model = load_model("models/color_model.keras")

class_names = ['T-shirt','Trouser','Pullover','Dress','Coat',
               'Sandal','Shirt','Sneaker','Bag','Ankle boot']

color_names = ['Red','Green','Blue','Yellow','Black','White']

icons = {
"T-shirt":"👕","Trouser":"👖","Pullover":"🧥",
"Dress":"👗","Coat":"🧥","Sandal":"👡",
"Shirt":"👔","Sneaker":"👟","Bag":"👜",
"Ankle boot":"🥾"
}

# ---------------- TITLE ----------------
st.markdown("<h1 style='text-align:center'>Fashion AI Classifier</h1>", unsafe_allow_html=True)

st.markdown("""
<div style='background:rgba(255,255,255,0.85);
padding:25px;border-radius:20px;
box-shadow:0 8px 25px rgba(0,0,0,0.15);'>
""", unsafe_allow_html=True)

# ---------------- MULTIPLE UPLOAD ----------------
files = st.file_uploader(
"Upload Clothing Images",
type=["jpg","png","jpeg"],
accept_multiple_files=True
)



if files:

    for file in files:

        img = Image.open(file)

        mnist_img = convert_to_mnist_format(img)

        col1, col2, col3 = st.columns([1,1,2])

        # ---------- ORIGINAL ----------
        with col1:
            st.image(img, caption="Uploaded Image", width=220)

        # ---------- MNIST PLOT ----------
        with col2:

            fig, ax = plt.subplots()
            ax.imshow(mnist_img, cmap="gray")
            ax.set_title("Model Input (28x28)")
            ax.axis("off")

            st.pyplot(fig)

        # ---------- PREDICTION ----------
        with col3:

            with st.spinner("Analyzing..."):
                time.sleep(1)

                gray_input = mnist_img / 255.0
                gray_input = gray_input.reshape(1,28,28,1)

                rgb_img = img.convert("RGB")
                rgb_arr = np.array(rgb_img)

                rgb_resized = cv2.resize(rgb_arr, (28,28))
                rgb_resized = rgb_resized / 255.0
                rgb_input = rgb_resized.reshape(1,28,28,3)

                cat_pred = category_model.predict(gray_input)
                col_pred = color_model.predict(rgb_input)

                category = class_names[np.argmax(cat_pred)]
                color = color_names[np.argmax(col_pred)]
                confidence = np.max(cat_pred)

                st.success(
                    f"{icons[category]} {color} {category} "
                    f"({confidence*100:.2f}%)"
                )

                if show_chart:
                    top3 = cat_pred[0].argsort()[-3:][::-1]

                    labels = [class_names[i] for i in top3]
                    values = [cat_pred[0][i] * 100 for i in top3]

                    fig = go.Figure(data=[go.Bar(x=labels, y=values)])
                    fig.update_layout(title="Top-3 Predictions", height=300)

                    st.plotly_chart(fig, use_container_width=True)

            st.markdown("</div>", unsafe_allow_html=True)



