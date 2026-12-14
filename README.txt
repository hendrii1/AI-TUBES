# Aplikasi Deteksi Emosi Wajah (FER-2013 & Streamlit)

**Informasi Mata Kuliah & Kelompok:**
- **Mata Kuliah:** Kecerdasan Artifisial dan Penerapannya (IS-05-01)
- **Anggota Kelompok:**
  - Muhammad Hendri Adi Fardana — `1204220127`
  - Renata Sava Amelia — `1204220039`
  - Asawinka Haritsuddin — `1204220092`

---

## Ringkasan Proyek

Proyek ini mengonversi citra ekspresi wajah menjadi format tabular (`fer2013.csv`), melatih model klasifikasi emosi (`emotion_model.h5`), dan menyajikannya melalui antarmuka web interaktif berbasis **Streamlit** (`app.py`) untuk mengklasifikasikan 7 label emosi: `Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, dan `Surprise`.

## Struktur Berkas

- `convert.py` — Membaca gambar latih (`48x48`, *grayscale*) per folder emosi, meratakannya menjadi piksel vektor, dan menyimpannya ke `fer2013.csv`.
- `train_model.py` — Melatih model dari `fer2013.csv` dan menyimpan bobot/model ke `emotion_model.h5`.
- `app.py` — Aplikasi web Streamlit untuk mengunggah gambar (`JPG`/`PNG`), melakukan praproses (`48x48`, *grayscale*, normalisasi `/ 255.0`), dan menampilkan prediksi emosi.
- `requiremen.txt` — Daftar pustaka Python yang digunakan proyek (`tensorflow`, `pandas`, `numpy`, `matplotlib`, `streamlit`, `pillow`, `scikit-learn`, `opencv-python`).

## Prasyarat & Instalasi

Pasang dependensi dari berkas `requiremen.txt` (hapus tanda `|` pada baris pertama `requiremen.txt` jika ada):

```bash
pip install -r requiremen.txt
```

## Tutorial Penggunaan

1. Unduh dataset pada tautan berikut: [FER-2013 di Kaggle](https://www.kaggle.com/datasets/msambare/fer2013).
2. Pada berkas `convert.py`, ubah nilai `train_dir` dengan *path* yang sesuai ke folder tempat dataset latih (`train`) kamu berada. Misalnya, jika folder dataset ada di `C:/data/train`, ubah `train_dir` menjadi `train_dir = 'C:/data/train'`.
3. Jalankan berkas `convert.py` untuk menghasilkan berkas `fer2013.csv`:
   ```bash
   python convert.py
   ```
4. Jalankan berkas `train_model.py` untuk menghasilkan berkas model `emotion_model.h5`:
   ```bash
   python train_model.py
   ```
5. Jalankan aplikasi Streamlit pada terminal:
   ```bash
   streamlit run app.py
   ```
6. Akses aplikasi di peramban melalui `http://localhost:8501`.

## Catatan Teknis

- **Normalisasi & Bentuk Input:** `app.py` mengubah gambar menjadi *grayscale* (`L`), ukuran `48x48`, bentuk `(1, 48, 48, 1)`, dan menormalisasi piksel dengan `/ 255.0`. Pastikan praproses dan arsitektur input pada `train_model.py` selaras dengan `app.py`.
- **Berkas `train_model.py`:** Isi skrip `train_model.py` belum tercantum pada input saat ini; pastikan berkas tersebut tersedia di direktori yang sama sebelum menjalankan langkah ke-4.
