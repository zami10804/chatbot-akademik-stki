"""
Peringkasan ekstraktif.

- `summarize()`        : versi lama (ambil kalimat pertama yang layak), dipertahankan.
- `mmr_summarize()`    : BARU. Memilih kalimat dari dokumen hasil pencarian dengan
  Maximal Marginal Relevance: relevan terhadap query, tetapi tidak saling
  mengulang. Versi lama hanya mengambil 1 kalimat dari dokumen teratas, dan
  karena setiap dokumen di korpus hanya 1 kalimat, "ringkasan"-nya selalu sama
  persis dengan dokumen #1.
"""
import re

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize


def summarize(texts, max_sentences=3):
    """Ringkasan multi-dokumen sederhana: 1 kalimat utama dari tiap dokumen."""
    if isinstance(texts, str):
        texts = [texts]
    summaries = []
    for text in texts:
        text = re.sub(r"\s+", " ", str(text)).strip()
        for s in re.split(r"[.!?]", text):
            s = s.strip()
            if len(s.split()) >= 4:
                summaries.append(s)
                break
        if len(summaries) >= max_sentences:
            break
    return summaries


def mmr_summarize(query_vec, doc_vecs, n=3, lam=0.7):
    """
    Pilih indeks dokumen dengan MMR.

    query_vec : vektor TF-IDF query (1 x V, sparse/dense)
    doc_vecs  : matriks TF-IDF kandidat (m x V)
    n         : jumlah kalimat yang dipilih
    lam       : bobot relevansi (1.0 = murni relevansi, 0.0 = murni keberagaman)
    Kembalikan list indeks baris doc_vecs yang terpilih (urut sesuai pilihan).
    """
    D = normalize(sparse.csr_matrix(doc_vecs))
    q = normalize(sparse.csr_matrix(query_vec))
    if D.shape[0] == 0:
        return []
    rel = (D @ q.T).toarray().ravel()
    sim = (D @ D.T).toarray()
    selected, candidates = [], list(range(D.shape[0]))
    while candidates and len(selected) < n:
        if selected:
            redundancy = sim[np.ix_(candidates, selected)].max(axis=1)
        else:
            redundancy = np.zeros(len(candidates))
        scores = lam * rel[candidates] - (1 - lam) * redundancy
        best = candidates[int(np.argmax(scores))]
        selected.append(best)
        candidates.remove(best)
    return selected


if __name__ == "__main__":
    docs = [
        "Ujian daring memiliki batas waktu pengerjaan",
        "Ujian online dilakukan melalui LMS kampus",
        "Sistem proktor digunakan saat ujian online",
    ]
    print("=== RINGKASAN ===")
    for s in summarize(docs):
        print("-", s)
