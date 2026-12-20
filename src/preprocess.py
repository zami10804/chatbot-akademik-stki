"""
Preprocessing teks Bahasa Indonesia.

Tahapan: case folding -> hapus angka & simbol -> tokenisasi -> normalisasi
kata tidak baku (slang) -> stopword removal -> stemming (Sastrawi).

Perbaikan dari versi sebelumnya:
- Kata negasi ("tidak", "belum", "tanpa", ...) dapat dipertahankan untuk
  analisis sentimen. Sebelumnya "tidak" ikut terbuang sebagai stopword,
  sehingga kalimat "wifi tidak bagus" terbaca POSITIF.
- Normalisasi slang umum (gak, ga, nggak, yg, lemot, ...).
- Stopword diperluas dengan kata tanya/pengisi khas pertanyaan chatbot
  ("bagaimana", "apa", "cara", "dong", ...).
- Stemming di-cache (lru_cache) karena Sastrawi relatif lambat.
"""
import re
from functools import lru_cache

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

_stemmer = StemmerFactory().create_stemmer()

# Kata negasi: dibuang untuk pencarian, DIPERTAHANKAN untuk sentimen.
NEGATION_WORDS = {"tidak", "tak", "bukan", "belum", "kurang", "jangan", "tanpa"}

# Normalisasi kata tidak baku -> baku
SLANG = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak",
    "enggak": "tidak", "engga": "tidak", "ngga": "tidak", "tdk": "tidak",
    "blm": "belum", "yg": "yang", "dgn": "dengan",
    "krn": "karena", "utk": "untuk", "sdh": "sudah", "udah": "sudah",
    "gmn": "bagaimana", "gimana": "bagaimana", "bgt": "banget",
    "lemot": "lambat", "lelet": "lambat", "elearning": "learning",
}

# Stopword tambahan khas kalimat tanya / percakapan chatbot
EXTRA_STOPWORDS = {
    "bagaimana", "apa", "kapan", "siapa", "berapa", "cara", "mohon", "dong",
    "sih", "ya", "kak", "min", "aku", "kamu", "gue", "gw", "nih", "tuh",
    "deh", "kah", "sangat", "sekali", "banget", "terlalu", "agar", "supaya",
    "bisakah", "tolong", "halo", "hai", "hi", "terima", "kasih", "makasih",
}

stopwords = (set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS) - NEGATION_WORDS


@lru_cache(maxsize=50_000)
def stem(token: str) -> str:
    """Stemming satu token dengan cache."""
    return _stemmer.stem(token)


def tokenize(text, *, remove_stopwords=True, keep_negation=False, do_stem=True):
    """Ubah teks mentah menjadi list token bersih."""
    if not isinstance(text, str):
        return []
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = []
    for tok in text.split():
        tok = SLANG.get(tok, tok)
        if len(tok) < 2:
            continue
        if tok in NEGATION_WORDS:
            if keep_negation:
                tokens.append(tok)
            continue
        if remove_stopwords and tok in stopwords:
            continue
        tokens.append(stem(tok) if do_stem else tok)
    return tokens


def preprocess(text):
    """Preprocessing untuk pencarian, klasifikasi & clustering (tanpa negasi)."""
    return " ".join(tokenize(text))


def preprocess_sentiment(text):
    """Preprocessing untuk model sentimen: negasi dipertahankan."""
    return " ".join(tokenize(text, keep_negation=True))
