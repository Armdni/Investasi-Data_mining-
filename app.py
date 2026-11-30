import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ==========================================
# 1. KONFIGURASI HALAMAN STREAMLIT
# ==========================================

st.set_page_config(
    page_title="Prediksi Investasi",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sistem Prediksi Investasi")
st.subheader("Klasifikasi Menggunakan Algoritma Decision Tree")

st.write(
    "Aplikasi ini digunakan untuk memprediksi keputusan investasi "
    "berdasarkan umur, status, penghasilan, dan hutang konsumtif."
)

# ==========================================
# 2. DATA TRAINING (19 DATA)
# ==========================================

data = {
    "Umur": [
        "Muda", "Muda", "Muda", "Muda", "Muda",
        "Paruh Baya", "Paruh Baya", "Paruh Baya",
        "Paruh Baya", "Paruh Baya", "Paruh Baya",
        "Paruh Baya", "Tua", "Tua", "Tua",
        "Tua", "Tua", "Tua", "Tua"
    ],

    "Status": [
        "Lajang", "Lajang", "Lajang",
        "Menikah", "Menikah",
        "Lajang", "Lajang", "Lajang",
        "Menikah", "Menikah", "Menikah", "Menikah",
        "Lajang", "Lajang", "Lajang",
        "Menikah", "Menikah", "Menikah", "Menikah"
    ],

    "Penghasilan": [
        "Sedang", "Rendah", "Rendah",
        "Sedang", "Rendah",
        "Tinggi", "Sedang", "Rendah",
        "Tinggi", "Sedang", "Sedang", "Rendah",
        "Tinggi", "Tinggi", "Rendah",
        "Tinggi", "Sedang", "Sedang", "Rendah"
    ],

    "Hutang Konsumtif": [
        "Ya", "Ya", "Tidak", "Ya", "Ya",
        "Ya", "Ya", "Tidak",
        "Ya", "Ya", "Tidak", "Ya",
        "Ya", "Tidak", "Tidak",
        "Ya", "Ya", "Tidak", "Ya"
    ],

    "Investasi": [
        "Tidak", "Tidak", "Ya", "Ya", "Tidak",
        "Tidak", "Tidak", "Ya",
        "Ya", "Ya", "Ya", "Ya",
        "Tidak", "Ya", "Tidak",
        "Ya", "Tidak", "Ya", "Tidak"
    ]
}

df = pd.DataFrame(data)

# ==========================================
# 3. MEMISAHKAN ATRIBUT DAN LABEL
# ==========================================

fitur = [
    "Umur",
    "Status",
    "Penghasilan",
    "Hutang Konsumtif"
]

X = df[fitur]
y = df["Investasi"]

# ==========================================
# 4. MEMBANGUN MODEL DECISION TREE
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
            fitur
        )
    ]
)

model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        (
            "classifier",
            DecisionTreeClassifier(
                criterion="entropy",
                random_state=42
            )
        )
    ]
)

# Melatih model menggunakan data training
model.fit(X, y)

# ==========================================
# 5. MENAMPILKAN DATA TRAINING
# ==========================================

st.header("1. Dataset Training")

st.write("Data pelatihan yang digunakan dalam proses klasifikasi:")

st.dataframe(df, use_container_width=True)

st.info(f"Jumlah data training: {len(df)} data")

# ==========================================
# 6. INPUT DATA TESTING
# ==========================================

st.header("2. Prediksi Data Testing")

st.write("Masukkan karakteristik data yang ingin diprediksi.")

with st.form("form_prediksi"):

    col1, col2 = st.columns(2)

    with col1:
        umur = st.selectbox(
            "Umur",
            ["Muda", "Paruh Baya", "Tua"],
            index=1
        )

        status = st.selectbox(
            "Status",
            ["Lajang", "Menikah"],
            index=1
        )

    with col2:
        penghasilan = st.selectbox(
            "Penghasilan",
            ["Tinggi", "Sedang", "Rendah"],
            index=2
        )

        hutang = st.selectbox(
            "Hutang Konsumtif",
            ["Ya", "Tidak"],
            index=1
        )

    tombol_prediksi = st.form_submit_button(
        "🔍 Prediksi Investasi",
        use_container_width=True
    )

# ==========================================
# 7. PROSES PREDIKSI
# ==========================================

if tombol_prediksi:

    data_testing = pd.DataFrame(
        [{
            "Umur": umur,
            "Status": status,
            "Penghasilan": penghasilan,
            "Hutang Konsumtif": hutang
        }]
    )

    hasil = model.predict(data_testing)[0]

    probabilitas = model.predict_proba(data_testing)[0]

    st.subheader("3. Hasil Prediksi")

    st.write("Data yang dimasukkan:")

    st.dataframe(data_testing, use_container_width=True)

    if hasil == "Ya":
        st.success("Hasil Prediksi: YA, melakukan investasi.")
    else:
        st.warning("Hasil Prediksi: TIDAK, tidak melakukan investasi.")

    st.write("Probabilitas Prediksi:")

    for kelas, nilai in zip(
        model.classes_,
        probabilitas
    ):
        st.write(f"{kelas}: {nilai * 100:.2f}%")

# ==========================================
# 8. PREDIKSI DATA SECARA MASSAL
# ==========================================

st.divider()

st.header("4. Prediksi Banyak Data (Upload CSV)")

st.write(
    "Fitur ini dapat digunakan untuk memprediksi data yang "
    "belum memiliki label Investasi, seperti data pada gambar pertama."
)

st.write("Upload file CSV dengan empat kolom berikut:")

st.code(
    "Umur,Status,Penghasilan,Hutang Konsumtif\n"
    "Muda,Lajang,Tinggi,Ya\n"
    "Paruh Baya,Menikah,Rendah,Tidak"
)

file = st.file_uploader(
    "Upload file CSV",
    type=["csv"]
)

if file is not None:

    try:
        data_baru = pd.read_csv(file)

        if not all(kolom in data_baru.columns for kolom in fitur):
            st.error(
                "Kolom CSV harus memiliki: "
                "Umur, Status, Penghasilan, Hutang Konsumtif."
            )
        elif data_baru[fitur].isnull().any().any():
            st.error("Data input masih memiliki nilai kosong.")
        else:
            hasil_massal = model.predict(data_baru[fitur])

            data_baru["Prediksi Investasi"] = hasil_massal

            st.subheader("Hasil Prediksi Data")

            st.dataframe(
                data_baru,
                use_container_width=True
            )

            csv_hasil = data_baru.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Hasil Prediksi CSV",
                data=csv_hasil,
                file_name="hasil_prediksi_investasi.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")

# ==========================================
# 9. INFORMASI MODEL
# ==========================================

st.divider()

st.header("5. Informasi Model")

st.write("Algoritma: Decision Tree")
st.write("Kriteria pemisahan: Entropy")
st.write("Jumlah data training:", len(df))
st.write("Jumlah atribut:", len(fitur))
st.write("Target klasifikasi: Investasi")
st.write("Kelas target: Ya dan Tidak")

st.caption(
    "Catatan: Model dilatih menggunakan seluruh 19 data training. "
    "Hasil prediksi merupakan hasil pembelajaran dari dataset tersebut."
)
