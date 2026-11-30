import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

st.set_page_config(page_title="Investasi • Naive Bayes", page_icon="💜", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:Nunito,sans-serif}
.stApp{background:linear-gradient(135deg,#fbf8ff,#f0e8fb 55%,#faf5ff)}
.block-container{max-width:1250px;padding-top:2rem}
.hero{background:linear-gradient(115deg,#8060b5,#b69add);padding:27px 30px;border-radius:22px;color:white;margin-bottom:20px;box-shadow:0 10px 25px #8060b533}
.hero h1{color:white;margin:0}.hero p{color:#f8f1ff;margin:8px 0 0}
div[data-testid="stMetric"]{background:white;border:1px solid #e8dcf7;padding:14px;border-radius:16px}
.stButton>button{background:#8968bd;color:white;border:0;border-radius:12px;font-weight:800}
.stButton>button:hover{background:#7150a7;color:white}
</style>
""",unsafe_allow_html=True)

FEATURES=["Umur","Status","Penghasilan","Hutang Konsumtif"]
TARGET="Investasi"

@st.cache_data
def load_data():
    return (pd.read_csv("data_pelatihan.csv").fillna(""),
            pd.read_csv("data_tes.csv").fillna(""))

def train_model(df):
    enc=OrdinalEncoder()
    X=enc.fit_transform(df[FEATURES].astype(str))
    le=LabelEncoder()
    y=le.fit_transform(df[TARGET].astype(str))
    model=CategoricalNB(alpha=1.0).fit(X,y)
    return model,enc,le

def predict(model,enc,le,df):
    X=enc.transform(df[FEATURES].astype(str))
    y=model.predict(X)
    prob=model.predict_proba(X)
    return le.inverse_transform(y),prob

train_df,test_df=load_data()
model,encoder,label_encoder=train_model(train_df)

st.markdown("""<div class="hero"><h1>💜 Investasi Naive Bayes</h1>
<p>Prototype klasifikasi keputusan investasi berdasarkan karakteristik nasabah.</p></div>""",unsafe_allow_html=True)
st.info("Model memakai Categorical Naive Bayes (alpha=1 / Laplace smoothing). Data pelatihan ditranskripsikan dari foto. Hasil merupakan simulasi pembelajaran, bukan rekomendasi investasi.")
a,b,c=st.columns(3)
a.metric("Data pelatihan",len(train_df))
b.metric("Kombinasi data tes",len(test_df))
c.metric("Fitur prediktor",len(FEATURES))

t1,t2,t3,t4=st.tabs(["📚 Dataset","🔮 Prediksi data tes","🪄 Prediksi data baru","📊 Evaluasi"])
with t1:
    x,y=st.columns(2)
    with x:
        st.subheader("Data pelatihan")
        st.dataframe(train_df,use_container_width=True,hide_index=True)
    with y:
        st.subheader("Data tes")
        st.caption("Kolom Investasi kosong berarti label pada gambar ditulis ???.")
        st.dataframe(test_df,use_container_width=True,hide_index=True)

with t2:
    pred,probs=predict(model,encoder,label_encoder,test_df)
    out=test_df.copy()
    out["Prediksi model"]=pred
    out["Probabilitas tertinggi (%)"]=(probs.max(axis=1)*100).round(2)
    out["Keterangan"]=np.where(out[TARGET].eq(""),"Prediksi untuk label ???","Label tersedia pada gambar")
    st.dataframe(out,use_container_width=True,hide_index=True)
    st.success(f"{(test_df[TARGET]=='').sum()} baris berlabel ??? diprediksi oleh model.")
    st.download_button("⬇️ Unduh hasil CSV",out.to_csv(index=False).encode("utf-8"),"hasil_prediksi.csv","text/csv")
    st.caption("Label yang sudah terisi pada gambar tetap ditampilkan. Kolom Prediksi model juga ditampilkan sebagai pembanding.")

with t3:
    st.subheader("Masukkan karakteristik nasabah")
    x,y=st.columns(2)
    with x:
        age=st.selectbox("Umur",["Muda","Paruh Baya","Tua"])
        status=st.selectbox("Status",["Lajang","Menikah"])
    with y:
        income=st.selectbox("Penghasilan",["Tinggi","Sedang","Rendah"])
        debt=st.selectbox("Hutang konsumtif",["Ya","Tidak"])
    if st.button("Prediksi investasi",use_container_width=True):
        one=pd.DataFrame([[age,status,income,debt]],columns=FEATURES)
        p,pr=predict(model,encoder,label_encoder,one)
        st.markdown(f"### Hasil prediksi: **{p[0]}**")
        st.progress(float(pr.max()))
        st.write(f"Probabilitas kelas hasil: **{pr.max()*100:.2f}%**")
        st.caption("Probabilitas model bukan jaminan perilaku atau keputusan seseorang.")

with t4:
    st.subheader("Confusion Matrix")
    st.write("Evaluasi dilakukan dengan membagi data pelatihan menjadi data latih dan data uji internal. Data tes pada gambar tidak dapat dipakai untuk evaluasi karena banyak label aktualnya belum diketahui.")
    Xraw=train_df[FEATURES].astype(str)
    yraw=train_df[TARGET].astype(str)
    Xtr,Xte,ytr,yte=train_test_split(Xraw,yraw,test_size=.30,random_state=42,stratify=yraw)
    enc=OrdinalEncoder()
    Xtr=enc.fit_transform(Xtr); Xte=enc.transform(Xte)
    le=LabelEncoder()
    ytr=le.fit_transform(ytr); yte=le.transform(yte)
    m=CategoricalNB(alpha=1.0).fit(Xtr,ytr)
    yp=m.predict(Xte)
    acc=accuracy_score(yte,yp)
    st.metric("Accuracy (hold-out)",f"{acc*100:.1f}%")
    cm=confusion_matrix(yte,yp,labels=np.arange(len(le.classes_)))
    fig,ax=plt.subplots(figsize=(5,3.5))
    ax.imshow(cm,cmap="Purples")
    ax.set_xticks(range(len(le.classes_)),le.classes_); ax.set_yticks(range(len(le.classes_)),le.classes_)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]): ax.text(j,i,str(cm[i,j]),ha="center",va="center")
    st.pyplot(fig)
    st.warning("Data pelatihan hanya 19 baris. Nilai evaluasi sangat tidak stabil dan hanya cocok sebagai demonstrasi metode.")

with st.expander("ℹ️ Metode yang digunakan"):
    st.markdown("""
    - **Fitur:** Umur, Status, Penghasilan, Hutang Konsumtif.
    - **Target:** Investasi (Ya/Tidak).
    - **Algoritma:** Categorical Naive Bayes karena semua fitur berbentuk kategori.
    - **Smoothing:** alpha=1 untuk menghindari probabilitas nol.
    - **Evaluasi:** hold-out split dari data pelatihan.
    """)
