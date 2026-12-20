import numpy as np
from sklearn.feature_selection import chi2


def df_threshold(X, vectorizer, min_df=2):
    """Hapus fitur yang muncul di < min_df dokumen."""
    df = np.asarray((X > 0).sum(axis=0)).flatten()
    mask = df >= min_df
    X_reduced = X[:, mask]
    selected_terms = vectorizer.get_feature_names_out()[mask]
    return X_reduced, selected_terms


def chi_square_selection(X, y, top_k=50):
    """Seleksi fitur berdasarkan Chi-Square."""
    scores, _ = chi2(X, y)
    scores = np.nan_to_num(scores)
    top_idx = scores.argsort()[::-1][:top_k]
    X_reduced = X[:, top_idx]
    return X_reduced, top_idx
