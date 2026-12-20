"""Klasifikasi KNN satu kalimat dari terminal."""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.engine import DEFAULT_K, AcademicChatbot  # noqa: E402


def main():
    bot = AcademicChatbot()
    query = input("Masukkan pertanyaan/dokumen:\n> ")
    label, conf, neighbors = bot.classify(query)
    print("\n=== HASIL KLASIFIKASI ===")
    print(f"Prediksi Kategori: {label} (keyakinan {conf:.0%}, k={DEFAULT_K})")
    print(f"\nTop-{len(neighbors)} Neighbors:")
    for d, lbl, s in neighbors:
        print(f"{d} | {lbl} | similarity={s:.3f}")


if __name__ == "__main__":
    main()
