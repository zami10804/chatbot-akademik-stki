"""
Analisis sentimen hybrid: Lexicon (dengan penanganan negasi) + Naive Bayes.

Perbaikan dari versi sebelumnya:
1. Model ML dilatih dari data/sentiment.csv (214 kalimat berlabel), bukan dari
   10 kalimat dummy. Model dummy memberi label Negatif untuk pertanyaan netral
   seperti "jadwal ujian akhir semester".
2. Kamus (lexicon) dicocokkan dengan benar. Sebelumnya teks di-stem dulu lalu
   dicocokkan ke kata berimbuhan ("membantu", "bermanfaat"), sehingga kata-kata
   itu TIDAK PERNAH cocok.
3. Negasi ditangani: "tidak bagus" -> negatif, "tidak sulit" -> positif.
4. Ada label Netral: skor gabungan = 0.5*skor_NB + 0.5*skor_lexicon; bila
   |skor| < 0.2 hasilnya Netral (pertanyaan biasa tidak dianggap keluhan).

Fungsi lama `predict_sentiment()` dan `analyze_detailed()` tetap tersedia.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

from src.preprocess import NEGATION_WORDS, preprocess_sentiment, stem, tokenize  # noqa: E402

DEFAULT_SENTIMENT_CSV = os.path.join(_ROOT, "data", "sentiment.csv")

# ==========================================================
# 1. KAMUS (LEXICON) — ditulis dalam bentuk kata asli
# ==========================================================
POSITIVE_WORDS = {
    "mudah", "baik", "efektif", "fleksibel", "membantu", "praktis", "efisien",
    "nyaman", "bermanfaat", "bagus", "keren", "puas", "suka", "lancar",
    "jelas", "lengkap", "informatif", "ramah", "cepat", "tepat", "hebat",
    "unggul", "menarik", "solutif", "canggih", "stabil", "aman", "terjangkau",
    "rapi", "teratur", "optimal", "positif", "maju", "berkualitas", "semangat",
    "senang", "bersih", "responsif", "sabar", "memuaskan", "terawat",
}

NEGATIVE_WORDS = {
    "sulit", "kendala", "hambat", "gangguan", "lambat", "error", "masalah",
    "buruk", "kecewa", "benci", "ribet", "bingung", "kacau", "mahal", "rumit",
    "susah", "gagal", "rugi", "takut", "khawatir", "marah", "bosan", "jenuh",
    "macet", "down", "bug", "cacat", "telat", "payah", "parah", "aneh",
    "rusak", "kotor", "bau", "sempit", "panas", "berantakan", "frustasi",
    "pusing", "mengganggu", "lelah", "berbelit",
}
# Catatan: "tidak", "bukan", "jangan", "kurang" kini ditangani sebagai NEGASI,
# bukan kata negatif biasa (agar "tidak sulit" tidak terhitung negatif).

# Akar kata yang aman dicocokkan setelah stemming, mis. "memudahkan" -> "mudah",
# "kesulitan" -> "sulit". Akar ambigu ("tarik", "atur", "kualitas") sengaja
# tidak dimasukkan agar "mengatur waktu" tidak terbaca positif.
_SAFE_EXTRA_POS_ROOTS = {"bantu", "manfaat", "puas", "senang"}
_SAFE_EXTRA_NEG_ROOTS = {"ganggu", "hambat", "kecewa", "sulit", "susah", "lelah", "bingung"}

POS_ROOTS = {w for w in POSITIVE_WORDS if stem(w) == w} | _SAFE_EXTRA_POS_ROOTS
NEG_ROOTS = {w for w in NEGATIVE_WORDS if stem(w) == w} | _SAFE_EXTRA_NEG_ROOTS

NEUTRAL_THRESHOLD = 0.2  # |skor gabungan| < ambang -> Netral


def word_polarity(token):
    """+1 positif, -1 negatif, 0 netral untuk satu token (bentuk asli)."""
    if token in POSITIVE_WORDS:
        return 1
    if token in NEGATIVE_WORDS:
        return -1
    root = stem(token)
    if root in POS_ROOTS:
        return 1
    if root in NEG_ROOTS:
        return -1
    return 0


def lexicon_analyze(text):
    """Analisis lexicon dengan negasi. Kembalikan (skor, kata_pos, kata_neg)."""
    tokens = tokenize(text, keep_negation=True, do_stem=False)
    pos_found, neg_found = [], []
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        if tok in NEGATION_WORDS:
            # cari kata sentimen pada 2 token berikutnya lalu balik polaritasnya
            flipped = False
            for j in range(i + 1, min(i + 3, n)):
                pol = word_polarity(tokens[j])
                if pol:
                    phrase = f"{tok} {tokens[j]}"
                    (neg_found if pol > 0 else pos_found).append(phrase)
                    i, flipped = j + 1, True
                    break
            if not flipped:
                if tok == "kurang":  # "kurang" berdiri sendiri tetap negatif
                    neg_found.append(tok)
                i += 1
            continue
        pol = word_polarity(tok)
        if pol > 0:
            pos_found.append(tok)
        elif pol < 0:
            neg_found.append(tok)
        i += 1
    return len(pos_found) - len(neg_found), pos_found, neg_found


# ==========================================================
# 2. MODEL MACHINE LEARNING (Naive Bayes)
# ==========================================================
def build_ml_model():
    """Pipeline TF-IDF (unigram+bigram, agar 'tidak bagus' jadi fitur) + NB."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        MultinomialNB(alpha=0.5),
    )


_FALLBACK_TRAIN = [
    ("Pelayanan sangat memuaskan dan cepat", "Positif"),
    ("Website error terus susah login", "Negatif"),
    ("Admin ramah dan sangat membantu", "Positif"),
    ("Jaringan lambat sekali bikin emosi", "Negatif"),
]


class SentimentAnalyzer:
    """Analyzer hybrid yang dapat dilatih ulang dari CSV."""

    def __init__(self, csv_path=DEFAULT_SENTIMENT_CSV, threshold=NEUTRAL_THRESHOLD,
                 texts=None, labels=None):
        self.threshold = threshold
        self.model = build_ml_model()
        self.trained_on = 0
        self.source = "dummy"
        if texts is not None and labels is not None:
            self.source = "data kustom"
            texts, labels = list(texts), list(labels)
        else:
            texts, labels = self._load(csv_path)
        self.model.fit([preprocess_sentiment(t) for t in texts], labels)
        self.trained_on = len(texts)
        classes = list(self.model.classes_)
        self._pos_idx = classes.index("Positif") if "Positif" in classes else None

    def _load(self, csv_path):
        if csv_path and os.path.exists(csv_path):
            df = pd.read_csv(csv_path).dropna(subset=["text", "label"])
            df = df[df["label"].astype(str).str.strip() != ""]
            if len(df) >= 10:
                self.source = os.path.basename(csv_path)
                return df["text"].tolist(), df["label"].str.strip().tolist()
        return [t for t, _ in _FALLBACK_TRAIN], [lbl for _, lbl in _FALLBACK_TRAIN]

    def analyze(self, text, threshold=None):
        threshold = self.threshold if threshold is None else threshold
        lex_score, pos_found, neg_found = lexicon_analyze(text)
        hits = len(pos_found) + len(neg_found)
        lex_norm = lex_score / hits if hits else 0.0
        lexicon_label = "Positif" if lex_score > 0 else ("Negatif" if lex_score < 0 else "Netral")

        clean = preprocess_sentiment(text)
        proba = self.model.predict_proba([clean])[0]
        ml_label = self.model.classes_[int(np.argmax(proba))]
        ml_conf = float(np.max(proba))
        p_pos = float(proba[self._pos_idx]) if self._pos_idx is not None else 0.5
        ml_score = 2 * p_pos - 1  # -1 (negatif) .. +1 (positif)

        # Teks tanpa satu pun kata yang dikenal model -> netral, jangan ditebak
        known = bool(clean) and self.model[0].transform([clean]).nnz > 0
        if not known:
            ml_score = 0.0

        # Skor gabungan = rata-rata ML dan lexicon (lexicon = 0 bila tak ada kata
        # sentimen). Dataset latih hanya berisi opini Positif/Negatif, sehingga
        # NB cenderung "menebak" untuk pertanyaan netral; rata-rata ini membuat
        # model hanya memutuskan bila sinyalnya kuat.
        final_score = 0.5 * ml_score + 0.5 * lex_norm
        if final_score >= threshold:
            final_label = "Positif"
        elif final_score <= -threshold:
            final_label = "Negatif"
        else:
            final_label = "Netral"

        return {
            "text": text,
            "clean": clean,
            "lexicon_label": lexicon_label,
            "lexicon_score": lex_score,
            "words": {"pos": pos_found, "neg": neg_found},
            "ml_label": ml_label if known else None,
            "ml_conf": ml_conf if known else 0.0,
            "final_score": float(final_score),
            "final_label": final_label,
        }


_DEFAULT_ANALYZER = None


def get_default_analyzer():
    global _DEFAULT_ANALYZER
    if _DEFAULT_ANALYZER is None:
        _DEFAULT_ANALYZER = SentimentAnalyzer()
    return _DEFAULT_ANALYZER


# ==========================================================
# 3. API LAMA (kompatibel dengan modul lain)
# ==========================================================
def analyze_detailed(text):
    return get_default_analyzer().analyze(text)


def predict_sentiment(text):
    """Label akhir hybrid: Positif / Negatif / Netral."""
    return analyze_detailed(text)["final_label"]


def predict_lexicon(text):
    """Label murni dari lexicon (dipakai sebagai baseline evaluasi)."""
    score, _, _ = lexicon_analyze(text)
    return "Positif" if score > 0 else ("Negatif" if score < 0 else "Netral")


# ==========================================================
# 4. CLI DEMO
# ==========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo Sentimen (Hybrid: Lexicon + Naive Bayes)")
    parser.add_argument("--text", type=str, default="Sistem ini lambat tapi fiturnya lengkap")
    args = parser.parse_args()

    res = analyze_detailed(args.text)
    analyzer = get_default_analyzer()
    print("\n" + "=" * 50)
    print("   HASIL ANALISIS SENTIMEN")
    print("=" * 50)
    print(f"Input   : {res['text']}")
    print(f"Clean   : {res['clean']}")
    print("-" * 50)
    print("A. METODE LEXICON (dengan negasi)")
    print(f"   > Kata Positif : {res['words']['pos']}")
    print(f"   > Kata Negatif : {res['words']['neg']}")
    print(f"   > Skor         : {res['lexicon_score']}  -> {res['lexicon_label']}")
    print("-" * 20)
    print(f"B. NAIVE BAYES (dilatih dari {analyzer.source}, {analyzer.trained_on} data)")
    if res["ml_label"]:
        print(f"   > Prediksi     : {res['ml_label']} ({res['ml_conf']:.2%})")
    else:
        print("   > Tidak ada kata yang dikenal model -> diabaikan")
    print("=" * 50)
    final = res["final_label"]
    icon = "✅" if final == "Positif" else ("❌" if final == "Negatif" else "😐")
    print(f"KESIMPULAN AKHIR: {icon} {final.upper()} (skor {res['final_score']:+.2f})")
    print("=" * 50 + "\n")
