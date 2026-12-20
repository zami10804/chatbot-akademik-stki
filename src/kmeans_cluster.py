import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def run_kmeans(X, k, seed=42):
    model = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = model.fit_predict(X)
    return model, labels


def evaluate_kmeans(X, k_values, seed=42):
    """Silhouette score untuk tiap kandidat k."""
    results = {}
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = model.fit_predict(X)
        results[k] = float(silhouette_score(X, labels))
    return results


def get_top_terms_per_cluster(model, vectorizer, top_n=10):
    terms = vectorizer.get_feature_names_out()
    top_terms = {}
    for i, center in enumerate(model.cluster_centers_):
        top_idx = center.argsort()[::-1][:top_n]
        top_terms[i] = [terms[j] for j in top_idx]
    return top_terms


def get_top_docs_per_cluster(X, labels, doc_ids, cluster_id, top_n=5, model=None):
    """
    Dokumen paling representatif = jarak terdekat ke CENTROID cluster.

    Perbaikan: versi lama menghitung ((vec - vec.mean())**2).sum(), yaitu
    variansi vektor dokumen itu sendiri, bukan jaraknya ke pusat cluster.
    """
    labels = np.asarray(labels)
    idx = np.where(labels == cluster_id)[0]
    if len(idx) == 0:
        return []
    Xc = X[idx]
    Xc = Xc.toarray() if sparse.issparse(Xc) else np.asarray(Xc)
    if model is not None:
        center = model.cluster_centers_[cluster_id]
    else:
        center = Xc.mean(axis=0)
    dists = np.linalg.norm(Xc - center, axis=1)
    order = np.argsort(dists)[:top_n]
    return [(doc_ids[idx[i]], float(dists[i])) for i in order]
