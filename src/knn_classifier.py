"""
Klasifikasi KNN berbasis cosine similarity.

Perbaikan dari versi sebelumnya:
- Perhitungan similarity divektorisasi (perkalian matriks), bukan loop Python.
- Ada penjaga "di luar topik": bila semua tetangga punya similarity 0
  (query tidak memuat satu pun kata dari kosakata), model tidak lagi menebak
  label secara acak (sebelumnya selalu menjawab "Platform").
- `predict_with_confidence()` mengembalikan tingkat keyakinan (porsi bobot
  suara), berguna untuk ditampilkan di UI.
- `predict()` tetap kompatibel: mengembalikan (label, top_k_neighbors).
"""
import numpy as np
from scipy import sparse
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize

UNKNOWN_LABEL = "Di luar topik"


def cosine_similarity(vec1, vec2):
    """Cosine similarity dua vektor dense (dipertahankan untuk kompatibilitas)."""
    dot = np.dot(vec1, vec2)
    norm_a = np.linalg.norm(vec1)
    norm_b = np.linalg.norm(vec2)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def _as_row(q_vec):
    """Ubah query (dense 1-D / 2-D / sparse) menjadi baris CSR ter-normalisasi."""
    if sparse.issparse(q_vec):
        q = q_vec.tocsr()
    else:
        q = sparse.csr_matrix(np.asarray(q_vec, dtype=float).reshape(1, -1))
    return normalize(q)


class KNNClassifier:
    def __init__(self, k=3, min_similarity=1e-9):
        self.k = k
        self.min_similarity = min_similarity

    def fit(self, X, y, doc_ids=None):
        X = X if sparse.issparse(X) else sparse.csr_matrix(np.asarray(X, dtype=float))
        self.X = normalize(X.tocsr())
        self.y = np.asarray(y)
        self.doc_ids = list(doc_ids) if doc_ids is not None else list(range(len(self.y)))
        return self

    def similarities(self, q_vec):
        return (self.X @ _as_row(q_vec).T).toarray().ravel()

    def predict_with_confidence(self, q_vec, k=None):
        sims = self.similarities(q_vec)
        k = min(k or self.k, len(sims))
        top_idx = np.argsort(-sims, kind="stable")[:k]
        neighbors = [(self.doc_ids[i], self.y[i], float(sims[i])) for i in top_idx]

        votes = {}
        for _, label, sim in neighbors:
            if sim > self.min_similarity:
                votes[label] = votes.get(label, 0.0) + sim
        if not votes:
            return UNKNOWN_LABEL, 0.0, neighbors

        label = max(votes, key=votes.get)
        confidence = votes[label] / sum(votes.values())
        return label, float(confidence), neighbors

    def predict(self, q_vec):
        label, _, neighbors = self.predict_with_confidence(q_vec)
        return label, neighbors


def cross_val_predict_knn(X, y, k=3, n_splits=5, seed=42):
    """Prediksi out-of-fold untuk setiap dokumen (dipakai confusion matrix)."""
    y = np.asarray(y)
    X = X if sparse.issparse(X) else sparse.csr_matrix(np.asarray(X, dtype=float))
    X = X.tocsr()
    preds = np.empty(len(y), dtype=object)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in skf.split(X, y):
        knn = KNNClassifier(k=k).fit(X[train_idx], y[train_idx])
        for i in test_idx:
            preds[i] = knn.predict(X[i])[0]
    return preds


def evaluate_knn(X, y, k=3, n_splits=5, seed=42):
    """Evaluasi KNN dengan Stratified K-Fold. Kembalikan (accuracy, macro-F1) rata-rata."""
    y = np.asarray(y)
    X = X if sparse.issparse(X) else sparse.csr_matrix(np.asarray(X, dtype=float))
    X = X.tocsr()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    acc_scores, f1_scores = [], []
    for train_idx, test_idx in skf.split(X, y):
        knn = KNNClassifier(k=k).fit(X[train_idx], y[train_idx])
        preds = [knn.predict(X[i])[0] for i in test_idx]
        acc_scores.append(accuracy_score(y[test_idx], preds))
        f1_scores.append(f1_score(y[test_idx], preds, average="macro", zero_division=0))
    return float(np.mean(acc_scores)), float(np.mean(f1_scores))
