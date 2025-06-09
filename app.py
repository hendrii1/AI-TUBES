import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# Load model yang telah dilatih
model = load_model('emotion_model.h5')
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Fungsi untuk memprediksi ekspresi wajah
def predict_emotion(img):
    gray = img.convert('L').resize((48, 48))
    arr = np.array(gray).reshape(1, 48, 48, 1).astype('float32') / 255.0
    pred = model.predict(arr)
    return emotion_labels[np.argmax(pred)]

# UI Streamlit
st.title("Deteksi Emosi Wajah")
st.write("Unggah gambar wajah untuk memprediksi ekspresi emosi.")

uploaded_file = st.file_uploader("Pilih gambar wajah (JPG/PNG)", type=["jpg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Gambar Wajah", use_container_width=True)
    result = predict_emotion(image)
    st.success(f"Emosi Terdeteksi: **{result}**")
