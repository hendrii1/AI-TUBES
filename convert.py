import os
import numpy as np
from PIL import Image
import pandas as pd

# Path ke folder dataset (pastikan sudah benar)
train_dir = r'E:\Guilotine File\Telyu Sby\Semester 6\AI\project\train'  # Ganti dengan path folder Train kamu
emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
output_file = 'fer2013.csv'

# Fungsi untuk membaca gambar dan mengonversinya menjadi vektor
def process_images():
    pixels = []
    labels = []
    for label, emotion in enumerate(emotions):
        emotion_dir = os.path.join(train_dir, emotion)  # Folder untuk setiap emosi
        if not os.path.exists(emotion_dir):
            print(f"Folder {emotion_dir} tidak ditemukan!")
            continue
        for filename in os.listdir(emotion_dir):
            if filename.endswith('.jpg') or filename.endswith('.png'):
                img_path = os.path.join(emotion_dir, filename)
                img = Image.open(img_path)
                img = img.convert('L')  # Convert to grayscale
                img = img.resize((48, 48))  # Resize gambar ke 48x48
                img_array = np.array(img).flatten()  # Flatten image to a vector
                pixels.append(img_array)
                labels.append(label)
    
    return np.array(pixels), np.array(labels)

# Proses gambar dan dapatkan vektor serta label
X, y = process_images()

# Membuat DataFrame dan simpan ke CSV
df = pd.DataFrame({
    'pixels': [' '.join(map(str, x)) for x in X],
    'emotion': y
})

df.to_csv(output_file, index=False)
print(f"CSV disimpan di {output_file}")
