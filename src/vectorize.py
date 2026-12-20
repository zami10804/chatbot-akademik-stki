from sklearn.feature_extraction.text import TfidfVectorizer

# Konfigurasi default dipertahankan agar hasil notebook lama tetap sama.
DEFAULT_TFIDF = dict(min_df=1, ngram_range=(1, 1))


def make_vectorizer(**kwargs):
    params = {**DEFAULT_TFIDF, **kwargs}
    return TfidfVectorizer(**params)


def tfidf_vectorize(texts, **kwargs):
    """Untuk eksperimen (kmeans, evaluasi). Kembalikan (X, vectorizer)."""
    vectorizer = make_vectorizer(**kwargs)
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


def build_tfidf(texts, **kwargs):
    """Untuk aplikasi (search, classify). Kembalikan (vectorizer, X)."""
    vectorizer = make_vectorizer(**kwargs)
    X = vectorizer.fit_transform(texts)
    return vectorizer, X
