"""Halaman evaluasi: retrieval, klasifikasi KNN, dan sentimen."""
import pandas as pd
import streamlit as st

from src.engine import DEFAULT_K
from ui.shared import (fmt_pct, get_bot, heatmap, knn_confusion, knn_grid_eval, line_chart,
                       retrieval_metrics, sentiment_eval)

st.title("📊 Evaluasi Model")
st.caption("Semua angka di halaman ini dihitung langsung dari dataset saat aplikasi berjalan. "
           "Klasifikasi memakai Stratified 5-Fold CV; TF-IDF di-fit ulang pada data latih "
           "tiap fold agar tidak terjadi kebocoran data.")

tab_ir, tab_knn, tab_senti = st.tabs(["🔍 Retrieval", "🏷️ Klasifikasi KNN", "😊 Sentimen"])

# ---------------------------------------------------------------
with tab_ir:
    m = retrieval_metrics()
    cols = st.columns(4)
    for col, key, help_ in zip(
        cols, ["P@5", "P@10", "R-Precision", "MAP"],
        ["Proporsi dokumen relevan di 5 teratas", "Proporsi dokumen relevan di 10 teratas",
         "Presisi pada peringkat R (R = jumlah dokumen relevan)", "Mean Average Precision"],
    ):
        col.metric(key, f"{m[key]:.3f}", help=help_, border=True)
    st.info(
        "**Cara membaca:** evaluasi *leave-one-out* — setiap dokumen dijadikan query, dan dokumen "
        "lain dengan **label kategori yang sama** dianggap relevan. Ini evaluasi **proksi**, karena "
        "dataset tidak memiliki penilaian relevansi manual per query.",
        icon=":material/info:",
    )

# ---------------------------------------------------------------
with tab_knn:
    grid = knn_grid_eval()
    best = grid.loc[grid["Accuracy"].idxmax()]
    c1, c2, c3 = st.columns(3)
    c1.metric("k terbaik (accuracy)", int(best["k"]), border=True)
    c2.metric("Accuracy", fmt_pct(best["Accuracy"]), border=True)
    c3.metric("Macro-F1", fmt_pct(best["Macro-F1"]), border=True)

    left, right = st.columns([4, 3], gap="large")
    with left:
        st.markdown("**Akurasi vs k** (garis putus-putus = k default aplikasi)")
        st.altair_chart(line_chart(grid, "k", ["Accuracy", "Macro-F1"], "k (jumlah tetangga)",
                                   "Skor", highlight_x=DEFAULT_K, y_domain=(0.4, 1.0)),
                        width="stretch")
        with st.expander("Lihat tabel"):
            st.dataframe(grid.style.format({"Accuracy": "{:.3f}", "Macro-F1": "{:.3f}"}),
                         hide_index=True, width="stretch")
    with right:
        k_sel = st.selectbox("Confusion matrix untuk k =", grid["k"].tolist(),
                             index=grid["k"].tolist().index(DEFAULT_K))
        cm = knn_confusion(int(k_sel))
        st.altair_chart(heatmap(cm, "Prediksi", "Label asli"), width="stretch")
    st.caption("Kode asli memakai k=3 dengan komentar 'k terbaik'; hasil CV di atas menunjukkan "
               "k yang lebih besar memberi akurasi lebih tinggi pada dataset ini.")

# ---------------------------------------------------------------
with tab_senti:
    summary, preds = sentiment_eval()
    st.markdown("**Perbandingan metode (5-fold CV, 214 kalimat berlabel)**")
    st.dataframe(
        summary, hide_index=True, width="stretch",
        column_config={
            "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0, max_value=1, format="%.3f"),
            "Macro-F1": st.column_config.ProgressColumn("Macro-F1 (Pos/Neg)", min_value=0, max_value=1, format="%.3f"),
            "% Netral": st.column_config.ProgressColumn("Porsi dijawab Netral", min_value=0, max_value=1, format="%.3f"),
        },
    )
    hy = preds[preds["Hybrid"] != "Netral"]
    acc_decided = (hy["Hybrid"] == hy["label"]).mean() if len(hy) else 0.0
    st.info(
        f"Dataset hanya berisi label **Positif/Negatif**, sehingga jawaban *Netral* dihitung salah. "
        f"Hybrid sengaja lebih berhati-hati: saat ia memutuskan (bukan Netral), akurasinya "
        f"**{acc_decided:.1%}**. Sikap ini dipilih agar pertanyaan biasa di chatbot tidak "
        "dianggap keluhan.", icon=":material/info:",
    )

    left, right = st.columns(2, gap="large")
    with left:
        method = st.segmented_control("Confusion matrix", ["Hybrid", "Naive Bayes", "Lexicon"],
                                      default="Hybrid")
        method = method or "Hybrid"
        order = ["Negatif", "Netral", "Positif"]
        cm = pd.crosstab(preds["label"], preds[method]).reindex(
            index=["Negatif", "Positif"], columns=order, fill_value=0)
        st.altair_chart(heatmap(cm, "Prediksi", "Label asli"), width="stretch")
    with right:
        st.markdown("**🧪 Coba sendiri**")
        txt = st.text_input("Tulis kalimat opini", "Wifi kampus tidak bagus dan sering lemot")
        if txt:
            res = get_bot().sentiment(txt)
            c1, c2, c3 = st.columns(3)
            c1.metric("Lexicon", res["lexicon_label"])
            c2.metric("Naive Bayes", res["ml_label"] or "—")
            c3.metric("Hybrid", res["final_label"], f"{res['final_score']:+.2f}", delta_color="off")
            st.caption(f"Positif: {', '.join(res['words']['pos']) or '—'} · "
                       f"Negatif: {', '.join(res['words']['neg']) or '—'}")

    with st.expander("🔎 Analisis kesalahan (Hybrid salah tegas)"):
        wrong = preds[(preds["Hybrid"] != preds["label"]) & (preds["Hybrid"] != "Netral")]
        st.dataframe(wrong[["text", "label", "Hybrid", "Naive Bayes", "Lexicon"]],
                     hide_index=True, width="stretch")
