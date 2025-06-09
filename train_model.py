import os
import numpy as np
from PIL import Image
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import models, layers
from sklearn.model_selection import train_test_split

# Path ke folder dataset
train_dir = r'E:\Guilotine File\Telyu Sby\Semester 6\AI\project\train'  # Ganti dengan path folder Train kamu
emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']  # Sesuaikan dengan nama folder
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

# Membagi data menjadi training dan testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Reshaping gambar menjadi 48x48 piksel (input CNN)
X_train = X_train.reshape(-1, 48, 48, 1).astype('float32') / 255
X_test = X_test.reshape(-1, 48, 48, 1).astype('float32') / 255

# One-hot encode label
y_train = to_categorical(y_train, 7)
y_test = to_categorical(y_test, 7)

# Membangun model CNN
model = models.Sequential([
    layers.Conv2D(64, (3, 3), activation='relu', input_shape=(48, 48, 1)),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(256, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.Dense(7, activation='softmax')  # 7 emosi
])

# Kompilasi model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Melatih model
model.fit(X_train, y_train, epochs=20, batch_size=64, validation_data=(X_test, y_test))

# Evaluasi model
loss, accuracy = model.evaluate(X_test, y_test)
print(f'Model accuracy: {accuracy * 100:.2f}%')

# Simpan model
model.save('emotion_model.h5')
