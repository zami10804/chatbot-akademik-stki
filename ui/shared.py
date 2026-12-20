"""Komponen bersama untuk semua halaman Streamlit (cache model, evaluasi, grafik)."""
import importlib.util
import inspect
import os
import tempfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.engine import DOCS_CSV, SENTIMENT_CSV, AcademicChatbot

# ---------------------------------------------------------------
# Model & data (dimuat sekali per server)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="⏳ Memuat dataset & melatih model (sekali saja)…")
def get_bot():
    return AcademicChatbot()


@st.cache_data
def load_docs():
    return pd.read_csv(DOCS_CSV)


@st.cache_data
def load_sentiment_data():
    return pd.read_csv(SENTIMENT_CSV).dropna(subset=["text", "label"])


# ---------------------------------------------------------------
# Input suara (opsional, butuh paket openai-whisper + ffmpeg)
# ---------------------------------------------------------------
WHISPER_MODEL = os.environ.get("STKI_WHISPER_MODEL", "base")


def voice_available():
    return importlib.util.find_spec("whisper") is not None


def chat_input_supports_audio():
    return "accept_audio" in inspect.signature(st.chat_input).parameters


@st.cache_resource(show_spinner="⏳ Memuat model Whisper…")
def _get_whisper(name):
    import whisper  # noqa: WPS433 (opsional)
    return whisper.load_model(name)


def transcribe(audio_file):
    """Transkripsi rekaman (UploadedFile) ke teks Bahasa Indonesia."""
    model = _get_whisper(WHISPER_MODEL)
    suffix = os.path.splitext(getattr(audio_file, "name", "") or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_file.getvalue())
        path = tmp.name
    try:
        result = model.transcribe(path, language="id", fp16=False)
        return result.get("text", "").strip()
    finally:
        os.unlink(path)


# ---------------------------------------------------------------
# Evaluasi (di-cache agar halaman cepat)
# ---------------------------------------------------------------
@st.cache_data(show_spinner="⏳ Menghitung evaluasi retrieval…")
def retrieval_metrics():
    from src.evaluation import retrieval_loo
    from src.preprocess import preprocess
    df = load_docs()
    return retrieval_loo(df["text"].apply(preprocess).tolist(), df["label"].tolist())


@st.cache_data(show_spinner="⏳ Menjalankan 5-fold CV KNN…")
def knn_grid_eval(ks=tuple(range(1, 20, 2))):
    from src.evaluation import knn_grid
    df = load_docs()
    return knn_grid(df["text"].tolist(), df["label"].tolist(), ks=ks)


@st.cache_data(show_spinner="⏳ Menghitung confusion matrix…")
def knn_confusion(k):
    from src.evaluation import confusion_df, knn_cv
    df = load_docs()
    _, _, preds = knn_cv(df["text"].tolist(), df["label"].tolist(), k=k)
    labels = sorted(df["label"].unique())
    return confusion_df(df["label"].tolist(), list(preds), labels)


@st.cache_data(show_spinner="⏳ Menjalankan 5-fold CV sentimen…")
def sentiment_eval():
    from src.evaluation import sentiment_cv
    df = load_sentiment_data()
    return sentiment_cv(df["text"].tolist(), df["label"].tolist())


@st.cache_data(show_spinner="⏳ Menjalankan K-Means…")
def clustering_eval(k_min, k_max):
    from src.kmeans_cluster import evaluate_kmeans
    bot = get_bot()
    return evaluate_kmeans(bot.X, range(k_min, k_max + 1))


# ---------------------------------------------------------------
# Grafik (warna mengikuti tema di .streamlit/config.toml)
# ---------------------------------------------------------------
def is_dark():
    try:
        return st.context.theme.type == "dark"
    except Exception:  # versi lama / mode bare
        return False


def line_chart(df, x, y_cols, x_title, y_title, highlight_x=None, y_domain=(0, 1)):
    """Grafik garis dengan titik, tooltip, dan garis penanda nilai terpilih."""
    long = df.melt(id_vars=[x], value_vars=y_cols, var_name="Metrik", value_name="Nilai")
    base = alt.Chart(long).encode(
        x=alt.X(f"{x}:O", title=x_title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Nilai:Q", title=y_title, scale=alt.Scale(domain=list(y_domain))),
        color=alt.Color("Metrik:N", title=None, sort=y_cols,
                        legend=alt.Legend(orient="top") if len(y_cols) > 1 else None),
    )
    lines = base.mark_line(strokeWidth=2)
    points = base.mark_point(size=70, filled=True).encode(
        tooltip=[alt.Tooltip(f"{x}:O", title=x_title), "Metrik:N",
                 alt.Tooltip("Nilai:Q", format=".3f")]
    )
    layers = [lines, points]
    if highlight_x is not None:
        rule = alt.Chart(pd.DataFrame({x: [highlight_x]})).mark_rule(
            strokeDash=[4, 4], strokeWidth=1, opacity=0.6
        ).encode(x=f"{x}:O")
        layers.insert(0, rule)
    return alt.layer(*layers).properties(height=300)


def heatmap(matrix_df, x_title, y_title, value_title="Jumlah"):
    """Heatmap sekuensial (satu hue) dengan angka di tiap sel."""
    long = matrix_df.reset_index(names="__row").melt(
        id_vars="__row", var_name="__col", value_name="value")
    vmax = max(float(long["value"].max()), 1.0)
    dark = is_dark()
    # sel bernilai tinggi: gelap di mode terang, terang di mode gelap
    hi_text, lo_text = ("#0b0b0b", "#efefef") if dark else ("#ffffff", "#191919")
    base = alt.Chart(long).encode(
        x=alt.X("__col:N", title=x_title, sort=list(matrix_df.columns),
                axis=alt.Axis(labelAngle=-30 if len(matrix_df.columns) > 3 else 0,
                              labelOverlap=False, labelLimit=120)),
        y=alt.Y("__row:N", title=y_title, sort=list(matrix_df.index)),
    )
    rect = base.mark_rect(stroke="transparent", strokeWidth=2, cornerRadius=4).encode(
        color=alt.Color("value:Q", title=value_title, scale=alt.Scale(domain=[0, vmax])),
        tooltip=[alt.Tooltip("__row:N", title=y_title), alt.Tooltip("__col:N", title=x_title),
                 alt.Tooltip("value:Q", title=value_title)],
    )
    text = base.mark_text(fontSize=13, fontWeight=600).encode(
        text="value:Q",
        color=alt.condition(alt.datum.value > vmax * 0.55, alt.value(hi_text), alt.value(lo_text)),
    )
    n_rows = len(matrix_df.index)
    return (rect + text).properties(height=max(180, 56 * n_rows))


SENTI_STYLE = {
    "Positif": ("green", ":material/sentiment_satisfied:"),
    "Negatif": ("red", ":material/sentiment_dissatisfied:"),
    "Netral": ("gray", ":material/sentiment_neutral:"),
}


def fmt_pct(x):
    return f"{x * 100:.1f}%"


def np_safe(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError
