"""
Evaluasi analisis sentimen (Lexicon vs Naive Bayes vs Hybrid).

Perbaikan dari versi sebelumnya:
- "Baseline Lexicon" sebelumnya memanggil predict_sentiment(), yang ternyata
  mengembalikan label MODEL ML dummy, bukan lexicon. Kini benar-benar lexicon.
- TF-IDF dahulu di-fit pada SELURUH data sebelum split (kebocoran data).
  Kini memakai 5-fold CV dengan vectorizer di-fit di data latih tiap fold.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report  # noqa: E402

from src.evaluation import sentiment_cv  # noqa: E402


def main():
    print("=== ANALISIS SENTIMEN & EVALUASI ===\n")
    csv_path = os.path.join(PROJECT_ROOT, "data", "sentiment.csv")
    df = pd.read_csv(csv_path).dropna(subset=["text", "label"])
    df = df[df["label"].astype(str).str.strip() != ""]
    print(f"Data valid: {len(df)} baris | distribusi: {df['label'].value_counts().to_dict()}\n")

    summary, preds = sentiment_cv(df["text"].tolist(), df["label"].tolist())
    print("Ringkasan 5-fold CV ('Netral' dihitung salah karena data hanya Positif/Negatif):")
    print(summary.round(3).to_string(index=False))

    for method in ("Lexicon", "Naive Bayes", "Hybrid"):
        print(f"\n--- {method} ---")
        print(classification_report(preds["label"], preds[method], zero_division=0))

    print("\n--- Error Analysis (Hybrid, maks. 5 contoh) ---")
    wrong = preds[(preds["Hybrid"] != preds["label"]) & (preds["Hybrid"] != "Netral")]
    for i, row in enumerate(wrong.head(5).itertuples(), 1):
        print(f"[{i}] {row.text}\n    Asli: {row.label} | Prediksi: {row.Hybrid}")
    if wrong.empty:
        print("Tidak ada salah prediksi tegas (selain yang diberi label Netral).")


if __name__ == "__main__":
    main()
