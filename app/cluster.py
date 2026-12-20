"""Clustering K-Means + interpretasi topik dari terminal."""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd  # noqa: E402

from src.kmeans_cluster import (  # noqa: E402
    evaluate_kmeans, get_top_docs_per_cluster, get_top_terms_per_cluster, run_kmeans,
)
from src.preprocess import preprocess  # noqa: E402
from src.vectorize import tfidf_vectorize  # noqa: E402


def main():
    print("=== CLUSTERING & TOPIC MODELING ===")
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "ir_docs", "docs.csv"))
    X, vectorizer = tfidf_vectorize(df["text"].apply(preprocess))

    print("\nEvaluasi jumlah cluster (k=3 s.d. 8)...")
    scores = evaluate_kmeans(X, range(3, 9))
    for k, score in scores.items():
        print(f"k={k} -> Silhouette: {score:.4f}")
    best_k = max(scores, key=scores.get)
    print(f"\n>> Rekomendasi k terbaik: {best_k}")

    model, labels = run_kmeans(X, best_k)
    top_terms = get_top_terms_per_cluster(model, vectorizer, top_n=10)
    doc_ids = df["doc_id"].tolist()
    print("\n=== HASIL CLUSTERING (TOPIK) ===")
    for cid, terms in top_terms.items():
        print(f"\nCluster {cid} ({list(labels).count(cid)} dokumen)")
        print("Keywords :", ", ".join(terms))
        reps = get_top_docs_per_cluster(X, labels, doc_ids, cid, top_n=3, model=model)
        print("Dokumen representatif:", ", ".join(d for d, _ in reps))


if __name__ == "__main__":
    main()
