# 👕 Clothing Image Classification & Color Detection using Deep Learning

An end-to-end **Computer Vision project** that classifies clothing images and predicts clothing color using **Convolutional Neural Networks (CNNs)**.

The system includes an **interactive Streamlit web application** where users can upload clothing images and receive AI-based predictions.

---

## 🚀 Project Overview

This project demonstrates the application of Deep Learning techniques for **automatic clothing recognition**.

The system uses:

* A **Clothing Category Classification Model** to identify clothing type
* A **Clothing Color Detection Model** trained on a synthetic colored dataset
* A **Streamlit Web Interface** for real-time image prediction

This project simulates a **basic fashion image recognition system** similar to those used in e-commerce platforms for automatic product tagging.

---

## 🧠 Features

✅ Clothing category prediction using CNN
✅ Clothing color prediction using a separate CNN model
✅ Synthetic dataset generation for color learning
✅ Real-time predictions through Streamlit UI
✅ Modular machine learning pipeline
✅ Clean and scalable project structure
✅ Easy to extend for advanced computer vision tasks

---

## 🏗️ System Architecture

User uploads image
→ Image preprocessing
→ Clothing Category CNN
→ Clothing Color CNN
→ Combined prediction displayed

---

## 📂 Project Structure

```
fashion_ai_project/
│
├── create_color_dataset.py
├── model.py
├── train_color_model.py
├── app.py
│
├── data/
├── models/
└── README.md
```

---

## 📊 Dataset

* Base Dataset: Fashion-MNIST
* Contains 70,000 grayscale clothing images across 10 categories
* Synthetic RGB dataset created programmatically for color model training

### Clothing Categories

* T-shirt
* Trouser
* Pullover
* Dress
* Coat
* Sandal
* Shirt
* Sneaker
* Bag
* Ankle Boot

### Color Classes

* Red
* Green
* Blue
* Yellow
* Black
* White

---

## ⚙️ Installation

Install required libraries:

```
pip install tensorflow streamlit pillow numpy
```

---

## ▶️ How to Run

Generate color dataset:

```
python create_color_dataset.py
```

Train clothing classification model:

```
python model.py
```

Train color detection model:

```
python train_color_model.py
```

Run Streamlit application:

```
streamlit run app.py
```

Open browser:

```
http://localhost:8501
```

---

## 🎯 Sample Prediction

Upload clothing image → Model predicts:

```
Category: Shirt
Color: Blue
```

(Add screenshots here)

---

## 🧪 Model Details

### Clothing Classification Model

* CNN architecture
* Input: 28×28 grayscale image
* Output: 10 clothing classes

### Color Detection Model

* CNN architecture
* Input: 28×28 RGB image
* Output: 6 color classes

---

## 🔮 Future Enhancements

* Multi-output CNN for category + color prediction
* Pattern recognition (striped / plain / printed)
* Clothing similarity search using embeddings
* Object detection for multiple clothes
* Training on real-world fashion datasets
* Model deployment on cloud

---

## 🧑‍💻 Tech Stack

* Python
* TensorFlow / Keras
* Streamlit
* NumPy
* Pillow

---

## ⭐ Project Purpose

This project is built for learning **Deep Learning, Computer Vision, and ML system design**, and can be extended into advanced fashion AI applications.

---

## 📌 Author

Archana Hegde
