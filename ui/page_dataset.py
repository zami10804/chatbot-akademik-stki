"""Halaman dataset & informasi proyek."""
import streamlit as st

from src.engine import TOPIC_INFO
from ui.shared import get_bot, load_docs, load_sentiment_data

st.title("📚 Dataset & Tentang Proyek")
tab_docs, tab_senti, tab_about = st.tabs(["Dokumen IR", "Data Sentimen", "Tentang"])

with tab_docs:
    df = load_docs()
    c1, c2 = st.columns([1, 2])
    cats = c1.multiselect("Kategori", sorted(df["label"].unique()), default=sorted(df["label"].unique()))
    q = c2.text_input("Cari teks", placeholder="mis. zoom, ujian, sinyal")
    view = df[df["label"].isin(cats)]
    if q:
        view = view[view["text"].str.contains(q, case=False, regex=False)]
    st.caption(f"{len(view)} dari {len(df)} dokumen")
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={"text": st.column_config.TextColumn("Isi dokumen", width="large")})

with tab_senti:
    sd = load_sentiment_data()
    cols = st.columns(len(sd["label"].unique()) + 1)
    cols[0].metric("Total kalimat", len(sd), border=True)
    for col, (lbl, n) in zip(cols[1:], sd["label"].value_counts().items()):
        col.metric(lbl, n, border=True)
    lbl = st.segmented_control("Filter label", ["Semua", "Positif", "Negatif"], default="Semua")
    show = sd if lbl in (None, "Semua") else sd[sd["label"] == lbl]
    st.dataframe(show, hide_index=True, width="stretch")

with tab_about:
    bot = get_bot()
    st.markdown(
        """
### UAS Sistem Temu Kembali Informasi (STKI)
| | |
|---|---|
| **Nama** | Muhamad Aziz Zahrul Zamzami |
| **NIM** | A11.2023.15156 |
| **Kelas** | A11.4706 |
| **Mata Kuliah** | Sistem Temu Kembali Informasi |

### Alur kerja chatbot
1. **Preprocessing** — case folding, hapus simbol, normalisasi slang, stopword removal, stemming Sastrawi.
2. **Vektorisasi** — TF-IDF atas seluruh dokumen basis pengetahuan.
3. **Pencarian** — cosine similarity query vs dokumen, diambil top-k di atas ambang.
4. **Klasifikasi topik** — KNN (cosine, voting berbobot) dengan penjaga *di luar topik*.
5. **Sentimen** — hybrid: lexicon dengan penanganan negasi + Naive Bayes dari `data/sentiment.csv`.
6. **Ringkasan** — ekstraktif dengan *Maximal Marginal Relevance* (relevan & tidak berulang).
7. **Jawaban** — disusun hanya dari dokumen yang ditemukan, lengkap dengan ID sumbernya.
"""
    )
    st.markdown("### Topik basis pengetahuan")
    for k, v in TOPIC_INFO.items():
        n = int((bot.df["label"] == k).sum())
        st.markdown(f"- **{k}** ({n} dokumen) — {v}")
    st.caption(f"Kosakata TF-IDF: {len(bot.vocab)} term · Model sentimen dilatih dari "
               f"{bot.sentiment_model.trained_on} kalimat ({bot.sentiment_model.source}).")
