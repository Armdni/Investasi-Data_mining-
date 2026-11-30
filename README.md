# Investasi Naive Bayes — Streamlit
Prototype klasifikasi target Investasi (Ya/Tidak).

## Isi folder
- app.py: aplikasi Streamlit
- data_pelatihan.csv: 19 baris data pelatihan dari foto pertama
- data_tes.csv: 36 kombinasi data tes dari foto kedua; sel kosong mewakili ???
- requirements.txt: dependensi

## Menjalankan
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Catatan
Menggunakan Categorical Naive Bayes dengan Laplace smoothing (alpha=1), karena seluruh fitur prediktor kategorikal. Confusion Matrix dihitung melalui hold-out split data pelatihan, bukan data tes yang label aktualnya kosong. Jumlah data pelatihan hanya 19 baris sehingga hasil evaluasi sangat terbatas. Ini adalah contoh pembelajaran, bukan rekomendasi investasi.

## GitHub
Buat repository baru lalu unggah seluruh isi folder ini. Jangan unggah `.venv`.
