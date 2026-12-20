"""
Mesin Chatbot Akademik STKI.

Satu objek `AcademicChatbot` menggabungkan seluruh pipeline:
  preprocessing -> TF-IDF -> pencarian cosine -> klasifikasi KNN
  -> analisis sentimen hybrid -> ringkasan ekstraktif (MMR) -> jawaban.

Dipakai oleh antarmuka Streamlit (streamlit_app.py) maupun versi CLI
(app/search_plus.py), sehingga logika tidak lagi terduplikasi.
"""
import os
import re
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src.knn_classifier import UNKNOWN_LABEL, KNNClassifier
from src.preprocess import preprocess
from src.sentiment import NEUTRAL_THRESHOLD, SentimentAnalyzer
from src.summarizer import mmr_summarize
from src.vectorize import build_tfidf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_CSV = os.path.join(ROOT, "data", "ir_docs", "docs.csv")
SENTIMENT_CSV = os.path.join(ROOT, "data", "sentiment.csv")

# k terbaik pada 5-fold CV untuk k di {1,3,5,...,19} (lihat halaman Evaluasi)
DEFAULT_K = 9
DEFAULT_TOP_K = 5
DEFAULT_MIN_SIM = 0.10
DEFAULT_SUMMARY_SENTENCES = 3

TOPIC_INFO = {
    "Platform": "platform & aplikasi kuliah daring (Zoom, Google Meet, LMS, Classroom)",
    "Metode": "metode pembelajaran (sinkron, asinkron, hybrid, flipped classroom)",
    "Evaluasi": "ujian, kuis, dan penilaian secara daring",
    "Kendala": "kendala kuliah daring (jaringan, kuota, perangkat, fokus belajar)",
}

EXAMPLE_QUESTIONS = [
    "Platform apa saja yang dipakai untuk kuliah online?",
    "Apa itu pembelajaran asinkron?",
    "Bagaimana ujian online dilaksanakan?",
    "Koneksi internet saya sering lemot saat kuliah daring",
    "Apa kelebihan hybrid learning?",
]

_INTENT_KEYWORDS = {
    "greeting": {"halo", "hai", "hi", "hello", "hallo", "pagi", "siang", "sore", "malam",
                 "assalamualaikum", "permisi", "hey"},
    "thanks": {"terima", "kasih", "makasih", "thanks", "thank", "trims", "tengkyu"},
    "bye": {"bye", "dadah", "sampai", "jumpa", "keluar", "exit", "quit"},
    "help": {"bantuan", "help", "bisa", "siapa", "fitur", "menu", "kemampuan", "kamu", "anda"},
}

_INTENT_REPLIES = {
    "greeting": "Halo! 👋 Saya **Chatbot Akademik STKI**. Silakan tanyakan seputar perkuliahan daring.",
    "thanks": "Sama-sama! Semoga membantu. Silakan bertanya lagi kapan saja. 🙏",
    "bye": "Sampai jumpa! Semoga perkuliahan Anda lancar. 👋",
}

_QUESTION_WORDS = {"apa", "apakah", "bagaimana", "gimana", "kapan", "dimana", "mana",
                   "mengapa", "kenapa", "siapa", "berapa", "bisakah", "bolehkah"}


@dataclass
class SearchHit:
    rank: int
    doc_id: str
    text: str
    label: str
    score: float


@dataclass
class BotReply:
    query: str
    kind: str  # answer | intent | not_found | empty
    text: str
    category: str = ""
    category_conf: float = 0.0
    sentiment: dict = field(default_factory=dict)
    hits: list = field(default_factory=list)
    summary_ids: list = field(default_factory=list)
    clean_query: str = ""
    unknown_terms: list = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self):
        return asdict(self)


class AcademicChatbot:
    def __init__(self, docs_csv=DOCS_CSV, sentiment_csv=SENTIMENT_CSV, k=DEFAULT_K):
        df = pd.read_csv(docs_csv).dropna(subset=["text"]).reset_index(drop=True)
        if "doc_id" not in df.columns:
            df["doc_id"] = [f"D{i + 1:03d}" for i in range(len(df))]
        if "label" not in df.columns:
            df["label"] = "Umum"
        self.df = df
        self.clean_texts = df["text"].apply(preprocess).tolist()
        self.vectorizer, X = build_tfidf(self.clean_texts)
        self.X = normalize(X.tocsr())
        self.vocab = set(self.vectorizer.vocabulary_)
        self.knn = KNNClassifier(k=k).fit(self.X, df["label"].tolist(), df["doc_id"].tolist())
        self.sentiment_model = SentimentAnalyzer(csv_path=sentiment_csv)
        self.labels = sorted(df["label"].unique())

    # ---------- komponen ----------
    def vectorize(self, text):
        return self.vectorizer.transform([preprocess(text)])

    def search(self, query, top_k=DEFAULT_TOP_K, min_sim=DEFAULT_MIN_SIM, q_vec=None):
        q_vec = self.vectorize(query) if q_vec is None else q_vec
        sims = (self.X @ normalize(q_vec).T).toarray().ravel()
        order = np.argsort(-sims, kind="stable")[:top_k]
        hits = []
        for idx in order:
            if sims[idx] < min_sim or sims[idx] <= 0:
                break
            row = self.df.iloc[idx]
            hits.append(SearchHit(len(hits) + 1, str(row["doc_id"]), row["text"],
                                  str(row["label"]), float(sims[idx])))
        return hits

    def classify(self, query, k=None, q_vec=None):
        q_vec = self.vectorize(query) if q_vec is None else q_vec
        return self.knn.predict_with_confidence(q_vec, k=k)

    def sentiment(self, query, threshold=None):
        return self.sentiment_model.analyze(query, threshold=threshold)

    @staticmethod
    def detect_intent(query):
        words = set(re.findall(r"[a-z]+", query.lower()))
        for intent in ("thanks", "bye", "greeting", "help"):
            if words & _INTENT_KEYWORDS[intent]:
                return intent
        return None

    def _help_text(self):
        topics = "\n".join(f"- **{k}** — {v}" for k, v in TOPIC_INFO.items() if k in self.labels)
        return (
            f"Saya chatbot berbasis *Information Retrieval* dengan basis pengetahuan "
            f"**{len(self.df)} dokumen** tentang perkuliahan daring. Untuk setiap pertanyaan saya:\n"
            "1. mencari dokumen paling relevan (TF-IDF + cosine similarity),\n"
            "2. menebak topiknya (KNN),\n"
            "3. membaca sentimen kalimat Anda (Lexicon + Naive Bayes), dan\n"
            "4. merangkum jawabannya dari dokumen yang ditemukan.\n\n"
            f"Topik yang saya kuasai:\n{topics}"
        )

    # ---------- jawaban utama ----------
    def reply(self, query, top_k=DEFAULT_TOP_K, min_sim=DEFAULT_MIN_SIM, k=None,
              n_summary=DEFAULT_SUMMARY_SENTENCES, sentiment_threshold=None, mmr_lambda=0.7):
        t0 = time.perf_counter()
        query = (query or "").strip()
        if not query:
            return BotReply(query, "empty", "Silakan ketik pertanyaan terlebih dahulu.")

        clean = preprocess(query)
        clean_tokens = clean.split()
        unknown = sorted({t for t in clean_tokens if t not in self.vocab})
        q_vec = self.vectorizer.transform([clean])
        senti = self.sentiment(query, threshold=sentiment_threshold)

        def done(reply):
            reply.elapsed_ms = (time.perf_counter() - t0) * 1000
            return reply

        # Sapaan / ucapan terima kasih / bantuan (hanya bila tak ada isi topik)
        intent = self.detect_intent(query)
        if q_vec.nnz == 0 and intent:
            text = self._help_text() if intent == "help" else _INTENT_REPLIES[intent]
            if intent == "greeting":
                text += "\n\n" + self._help_text()
            return done(BotReply(query, "intent", text, sentiment=senti, clean_query=clean,
                                 unknown_terms=unknown))

        hits = self.search(query, top_k=top_k, min_sim=min_sim, q_vec=q_vec)
        if not hits:
            topics = ", ".join(f"**{t}**" for t in self.labels)
            text = (
                "Maaf, saya **tidak menemukan** informasi yang cukup relevan untuk pertanyaan itu "
                f"di basis pengetahuan saya ({len(self.df)} dokumen; topik: {topics}). "
                "Saya tidak akan mengarang jawaban.\n\n"
                "Coba gunakan kata kunci lain, misalnya *zoom*, *ujian online*, *hybrid learning*, "
                "atau *koneksi internet*."
            )
            if unknown:
                text += f"\n\nKata yang tidak dikenali: `{'`, `'.join(unknown[:8])}`"
            return done(BotReply(query, "not_found", text, sentiment=senti, clean_query=clean,
                                 unknown_terms=unknown))

        category, conf, _ = self.classify(query, k=k, q_vec=q_vec)

        # Ringkasan ekstraktif MMR dari dokumen yang lolos ambang
        idx_by_id = {d: i for i, d in enumerate(self.df["doc_id"].astype(str))}
        cand_rows = [idx_by_id[h.doc_id] for h in hits]
        picked = mmr_summarize(q_vec, self.X[cand_rows], n=min(n_summary, len(hits)), lam=mmr_lambda)
        summary_hits = [hits[i] for i in picked]

        # Susun jawaban
        is_question = "?" in query or bool(set(re.findall(r"[a-z]+", query.lower())) & _QUESTION_WORDS)
        # Kalimat empati hanya bila ada bukti kata sentimen eksplisit (lexicon),
        # agar pertanyaan biasa seperti "jadwal ujian" tidak dianggap keluhan.
        opener = ""
        if senti["final_label"] == "Negatif" and senti["words"]["neg"]:
            opener = "Saya memahami ada kendala atau keluhan yang Anda alami. "
        elif senti["final_label"] == "Positif" and senti["words"]["pos"] and not is_question:
            opener = "Senang mendengarnya! "

        if category == UNKNOWN_LABEL:
            topic_line = "Topiknya belum dapat dipastikan."
        elif conf < 0.5:
            topic_line = f"Topik paling mungkin: **{category}** (keyakinan rendah, {conf:.0%})."
        else:
            topic_line = f"Topik pertanyaan Anda: **{category}** (keyakinan {conf:.0%})."

        bullets = "\n".join(f"- {h.text}. `{h.doc_id}`" for h in summary_hits)
        text = f"{opener}{topic_line}\n\nBerikut informasi yang relevan dari basis pengetahuan:\n{bullets}"
        if hits[0].score < 0.25:
            text += ("\n\n_Catatan: kemiripan tertinggi hanya "
                     f"{hits[0].score:.2f}, jadi jawaban ini mungkin kurang tepat sasaran._")

        return done(BotReply(
            query, "answer", text, category=category, category_conf=conf, sentiment=senti,
            hits=[asdict(h) for h in hits], summary_ids=[h.doc_id for h in summary_hits],
            clean_query=clean, unknown_terms=unknown,
        ))


__all__ = ["AcademicChatbot", "BotReply", "SearchHit", "TOPIC_INFO", "EXAMPLE_QUESTIONS",
           "DEFAULT_K", "DEFAULT_TOP_K", "DEFAULT_MIN_SIM", "NEUTRAL_THRESHOLD", "UNKNOWN_LABEL"]
