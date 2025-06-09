Mata Kuliah = KECERDASAN ARTIFISIAL DAN PENERAPANNYA IS-05-01
Anggota Kelompok =
Renata Sava Amelia 1204220039
Asawinka Haritsuddin 1204220092
Muhammad Hendri Adi F. 1204220127

tutorial penggunaan:
1. unduh dataset pada link berikut: https://www.kaggle.com/datasets/msambare/fer2013
2. Pada file convert.py, ubah nilai train_dir dengan path yang sesuai ke folder tempat dataset latih (train) kamu berada. Misalnya, jika folder dataset ada di C:/data/train, ubah train_dir menjadi train_dir = 'C:/data/train'.
3. run file "convert.py", nanti akan muncul file baru "fer2013.csv"
4. run file "train_model.py", nanti akan muncul file baru "emotion_model.h5"
5. jalankan "streamlit run app.py" pada terminal
6. akses aplikasi pada http://localhost:8501
