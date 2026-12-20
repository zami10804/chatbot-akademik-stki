"""
Evaluasi sistem: retrieval, klasifikasi KNN, dan sentimen.

Semua evaluasi klasifikasi memakai Stratified K-Fold dengan TF-IDF yang
di-fit ulang HANYA pada data latih tiap fold (tanpa kebocoran data).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize

from src.knn_classifier import KNNClassifier
from src.preprocess import preprocess
from src.sentiment import SentimentAnalyzer, predict_lexicon
from src.vectorize import make_vectorizer


# ----------------------------------------------------------
# 1. Information Retrieval (leave-one-out)
# ----------------------------------------------------------
def retrieval_loo(clean_texts, labels, ks=(5, 10), **vec_kwargs):
    """
    Setiap dokumen dijadikan query; dokumen lain berlabel sama dianggap relevan.
    Ini evaluasi PROKSI (tidak ada relevance judgement manual di dataset).
    """
    labels = np.asarray(labels)
    X = normalize(make_vectorizer(**vec_kwargs).fit_transform(clean_texts))
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, -np.inf)
    n = len(labels)
    p_at = {k: [] for k in ks}
    aps, rprec = [], []
    for i in range(n):
        order = np.argsort(-S[i], kind="stable")[: n - 1]
        rel = labels[order] == labels[i]
        n_rel = rel.sum()
        for k in ks:
            p_at[k].append(rel[:k].mean())
        hits = np.cumsum(rel)
        precisions = hits / np.arange(1, len(rel) + 1)
        aps.append((precisions * rel).sum() / n_rel if n_rel else 0.0)
        rprec.append(rel[:n_rel].mean() if n_rel else 0.0)
    out = {f"P@{k}": float(np.mean(v)) for k, v in p_at.items()}
    out["R-Precision"] = float(np.mean(rprec))
    out["MAP"] = float(np.mean(aps))
    return out


# ----------------------------------------------------------
# 2. Klasifikasi KNN
# ----------------------------------------------------------
def knn_cv(raw_texts, labels, k=3, n_splits=5, seed=42, **vec_kwargs):
    """Kembalikan (accuracy, macro_f1, prediksi_out_of_fold)."""
    clean = np.asarray([preprocess(t) for t in raw_texts], dtype=object)
    y = np.asarray(labels)
    preds = np.empty(len(y), dtype=object)
    accs, f1s = [], []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(clean, y):
        vec = make_vectorizer(**vec_kwargs)
        Xtr = vec.fit_transform(clean[tr])
        Xte = vec.transform(clean[te])
        knn = KNNClassifier(k=k).fit(Xtr, y[tr])
        fold_pred = [knn.predict(Xte[i])[0] for i in range(Xte.shape[0])]
        preds[te] = fold_pred
        accs.append(accuracy_score(y[te], fold_pred))
        f1s.append(f1_score(y[te], fold_pred, average="macro", zero_division=0))
    return float(np.mean(accs)), float(np.mean(f1s)), preds


def knn_grid(raw_texts, labels, ks=(1, 3, 5, 7, 9), **vec_kwargs):
    rows = []
    for k in ks:
        acc, f1, _ = knn_cv(raw_texts, labels, k=k, **vec_kwargs)
        rows.append({"k": k, "Accuracy": acc, "Macro-F1": f1})
    return pd.DataFrame(rows)


def confusion_df(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=labels, columns=labels)


# ----------------------------------------------------------
# 3. Sentimen
# ----------------------------------------------------------
def sentiment_cv(texts, labels, n_splits=5, seed=42, threshold=None):
    """
    Bandingkan Lexicon, Naive Bayes, dan Hybrid dengan 5-fold CV.
    Ground truth hanya Positif/Negatif, jadi prediksi "Netral" dihitung salah;
    porsinya dilaporkan di kolom "% Netral".
    Kembalikan (tabel_ringkasan, dataframe_prediksi_out_of_fold).
    """
    texts = np.asarray(texts, dtype=object)
    y = np.asarray(labels)
    oof = {m: np.empty(len(y), dtype=object) for m in ("Lexicon", "Naive Bayes", "Hybrid")}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(texts, y):
        kw = {} if threshold is None else {"threshold": threshold}
        an = SentimentAnalyzer(texts=texts[tr], labels=y[tr], **kw)
        for i in te:
            res = an.analyze(texts[i])
            oof["Lexicon"][i] = predict_lexicon(texts[i])
            oof["Naive Bayes"][i] = res["ml_label"] or "Netral"
            oof["Hybrid"][i] = res["final_label"]
    rows = []
    for m, p in oof.items():
        rows.append({
            "Metode": m,
            "Accuracy": accuracy_score(y, p),
            "Macro-F1": f1_score(y, p, labels=["Negatif", "Positif"], average="macro", zero_division=0),
            "% Netral": float(np.mean(p == "Netral")),
        })
    pred_df = pd.DataFrame({"text": texts, "label": y, **oof})
    return pd.DataFrame(rows), pred_df
