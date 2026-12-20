"""Halaman clustering K-Means & interpretasi topik."""
import pandas as pd
import streamlit as st
from sklearn.metrics import adjusted_rand_score

from src.kmeans_cluster import get_top_docs_per_cluster, get_top_terms_per_cluster, run_kmeans
from ui.shared import clustering_eval, get_bot, heatmap, line_chart

bot = get_bot()
st.title("🧩 Clustering Topik (K-Means)")
st.caption("Pengelompokan dokumen tanpa label (unsupervised) pada vektor TF-IDF. "
           "Jumlah cluster dipilih dengan Silhouette Score.")

K_MIN, K_MAX = 3, 8  # sesuai rentang pada soal / app/cluster.py
scores = clustering_eval(K_MIN, K_MAX)
sdf = pd.DataFrame({"k": list(scores), "Silhouette": list(scores.values())})
best_k = int(sdf.loc[sdf["Silhouette"].idxmax(), "k"])

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("**Silhouette Score vs k** (lebih tinggi = cluster lebih terpisah)")
    ymax = max(0.05, round(sdf["Silhouette"].max() * 1.3, 3))
    st.altair_chart(line_chart(sdf, "k", ["Silhouette"], "k (jumlah cluster)", "Silhouette",
                               highlight_x=best_k, y_domain=(0, ymax)), width="stretch")
with right:
    k = st.slider("Jumlah cluster (k)", K_MIN, K_MAX, best_k,
                  help=f"Default = k dengan silhouette tertinggi ({best_k}).")
    model, labels = run_kmeans(bot.X, k)
    ari = adjusted_rand_score(bot.df["label"], labels)
    c1, c2 = st.columns(2)
    c1.metric("Silhouette", f"{scores[k]:.3f}", border=True)
    c2.metric("ARI vs label asli", f"{ari:.3f}", border=True,
              help="Adjusted Rand Index: 1 = cluster identik dengan 4 kategori asli, 0 = acak.")
    st.caption("Silhouette di semua k sangat rendah (< 0,05): tiap dokumen hanya 5–9 kata "
               "sehingga vektor TF-IDF sangat jarang (sparse) dan cluster saling tumpang-tindih. "
               "Karena itu pilihan k ini lemah; bandingkan juga dengan ARI.")

st.divider()
st.markdown("**Komposisi cluster terhadap kategori asli**")
ct = pd.crosstab(pd.Series(labels, name="Cluster").map(lambda c: f"C{c}"), bot.df["label"])
st.altair_chart(heatmap(ct, "Kategori asli", "Cluster", "Dokumen"), width="stretch")

st.markdown("**Interpretasi topik per cluster**")
terms = get_top_terms_per_cluster(model, bot.vectorizer, top_n=8)
doc_ids = bot.df["doc_id"].tolist()
text_by_id = dict(zip(bot.df["doc_id"], bot.df["text"]))
rows = []
for cid, t in terms.items():
    reps = get_top_docs_per_cluster(bot.X, labels, doc_ids, cid, top_n=2, model=model)
    members = bot.df["label"][labels == cid]
    rows.append({
        "Cluster": f"C{cid}",
        "Jumlah": int((labels == cid).sum()),
        "Kategori dominan": f"{members.mode().iat[0]} ({members.value_counts(normalize=True).iat[0]:.0%})",
        "Kata kunci": ", ".join(t),
        "Dokumen paling representatif": " | ".join(f"{d}: {text_by_id[d]}" for d, _ in reps),
    })
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
             column_config={"Kata kunci": st.column_config.TextColumn(width="medium"),
                            "Dokumen paling representatif": st.column_config.TextColumn(width="large")})
