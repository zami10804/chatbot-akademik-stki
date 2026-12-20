"""Halaman utama: percakapan dengan chatbot."""
import json
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from src.engine import (DEFAULT_K, DEFAULT_MIN_SIM, DEFAULT_TOP_K, EXAMPLE_QUESTIONS,
                        NEUTRAL_THRESHOLD, UNKNOWN_LABEL)
from ui.shared import (SENTI_STYLE, chat_input_supports_audio, get_bot, np_safe, transcribe,
                       voice_available)

bot = get_bot()
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("pending_prompt", None)

VOICE_ON = voice_available() and chat_input_supports_audio()


def queue_prompt(text):
    ss.pending_prompt = text


def _on_pick(key):
    value = ss.get(key)
    if value:
        ss.pending_prompt = value
    ss[key] = None


# ---------------------------------------------------------------
# Sidebar: pengaturan
# ---------------------------------------------------------------
with st.sidebar:
    st.subheader("⚙️ Pengaturan")
    top_k = st.slider("Jumlah dokumen ditampilkan", 3, 10, DEFAULT_TOP_K)
    min_sim = st.slider("Ambang kemiripan minimum", 0.0, 0.5, DEFAULT_MIN_SIM, 0.01,
                        help="Dokumen dengan cosine similarity di bawah ambang ini diabaikan. "
                             "Bila tidak ada yang lolos, chatbot menjawab 'tidak ditemukan'.")
    with st.expander("Lanjutan"):
        k = st.slider("k pada KNN", 1, 19, DEFAULT_K, 2,
                      help=f"k={DEFAULT_K} terbaik pada 5-fold CV (lihat halaman Evaluasi).")
        senti_t = st.slider("Ambang netral sentimen", 0.0, 0.6, NEUTRAL_THRESHOLD, 0.05,
                            help="|skor| di bawah ambang ini dianggap Netral.")
        typing = st.toggle("Efek mengetik", value=True)
    show_details = st.toggle("Tampilkan detail analisis", value=True)

    st.divider()
    st.pills("💡 Contoh pertanyaan", EXAMPLE_QUESTIONS, key="side_pick",
             on_change=_on_pick, args=("side_pick",))

    st.divider()
    c1, c2 = st.columns(2)
    if c1.button("🗑️ Hapus", width="stretch", disabled=not ss.messages):
        ss.messages = []
        st.rerun()
    export = "\n\n".join(
        f"**{'Anda' if m['role'] == 'user' else 'Bot'}** ({m.get('time', '')}):\n{m['content']}"
        for m in ss.messages
    )
    c2.download_button("⬇️ Unduh", export or "-", file_name="percakapan_chatbot_stki.md",
                       mime="text/markdown", width="stretch", disabled=not ss.messages)
    if not voice_available():
        st.caption("🎤 Input suara nonaktif. Pasang paket di `requirements-voice.txt` untuk mengaktifkan.")


# ---------------------------------------------------------------
# Tampilan detail jawaban
# ---------------------------------------------------------------
def render_badges(r):
    s = r.get("sentiment") or {}
    with st.container(horizontal=True, gap="small"):
        if r["kind"] == "answer":
            color = "blue" if r["category"] != UNKNOWN_LABEL else "gray"
            st.badge(f"Topik: {r['category']} · {r['category_conf']:.0%}", color=color,
                     icon=":material/label:")
        if s:
            color, icon = SENTI_STYLE.get(s["final_label"], ("gray", None))
            st.badge(f"Sentimen: {s['final_label']} ({s['final_score']:+.2f})", color=color, icon=icon)
        if r["kind"] == "answer":
            st.badge(f"{len(r['hits'])} dokumen", color="gray", icon=":material/description:")
        st.badge(f"{r['elapsed_ms']:.0f} ms", color="gray", icon=":material/timer:")


def render_details(r):
    s = r.get("sentiment") or {}
    with st.expander("🔎 Detail analisis", expanded=False):
        tab_docs, tab_senti, tab_pre = st.tabs(["📚 Dokumen", "😊 Sentimen", "🧹 Preprocessing"])
        with tab_docs:
            if r["hits"]:
                df = pd.DataFrame(r["hits"])
                df["Dipakai"] = df["doc_id"].isin(r["summary_ids"])
                st.dataframe(
                    df[["rank", "doc_id", "label", "text", "score", "Dipakai"]],
                    hide_index=True, width="stretch",
                    column_config={
                        "rank": st.column_config.NumberColumn("#", width="small"),
                        "doc_id": st.column_config.TextColumn("ID", width="small"),
                        "label": st.column_config.TextColumn("Kategori", width="small"),
                        "text": st.column_config.TextColumn("Isi dokumen", width="large"),
                        "score": st.column_config.ProgressColumn(
                            "Cosine similarity", min_value=0.0, max_value=1.0, format="%.3f"),
                        "Dipakai": st.column_config.CheckboxColumn(
                            "Di jawaban", help="Dipilih ringkasan MMR (relevan & tidak berulang)"),
                    },
                )
            else:
                st.info("Tidak ada dokumen yang melewati ambang kemiripan.")
        with tab_senti:
            if s:
                c1, c2, c3 = st.columns(3)
                c1.metric("Lexicon", s["lexicon_label"], f"skor {s['lexicon_score']:+d}",
                          delta_color="off")
                c2.metric("Naive Bayes", s["ml_label"] or "—",
                          f"{s['ml_conf']:.0%} yakin" if s["ml_label"] else "tak ada kata dikenal",
                          delta_color="off")
                c3.metric("Hybrid (akhir)", s["final_label"], f"{s['final_score']:+.2f}",
                          delta_color="off")
                st.markdown(
                    f"**Kata positif:** {', '.join(s['words']['pos']) or '—'}  \n"
                    f"**Kata negatif:** {', '.join(s['words']['neg']) or '—'}"
                )
                st.caption("Skor akhir = 0,5 × skor Naive Bayes + 0,5 × skor lexicon. "
                           "|skor| < ambang ⇒ Netral.")
        with tab_pre:
            st.markdown(f"**Teks bersih (stem):** `{r['clean_query'] or '—'}`")
            if r["unknown_terms"]:
                st.markdown("**Tidak ada di kosakata:** " +
                            ", ".join(f"`{t}`" for t in r["unknown_terms"]))
            st.caption("Case folding → hapus simbol → normalisasi slang → stopword → stemming Sastrawi")


def render_assistant(m):
    st.markdown(m["content"])
    r = m.get("reply")
    if r and r["kind"] in ("answer", "not_found"):
        render_badges(r)
        if show_details:
            render_details(r)


# ---------------------------------------------------------------
# Halaman
# ---------------------------------------------------------------
st.title("🎓 Chatbot Akademik STKI")
st.caption(f"Tanya seputar perkuliahan daring. Jawaban diambil dari {len(bot.df)} dokumen "
           "basis pengetahuan — bukan dikarang. Setiap kalimat diberi ID dokumen sumbernya.")

for m in ss.messages:
    with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🤖"):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_assistant(m)

if not ss.messages and not ss.pending_prompt:
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(
            "Halo! 👋 Saya bisa membantu menjawab pertanyaan tentang **platform**, **metode**, "
            "**evaluasi**, dan **kendala** perkuliahan daring. Coba salah satu pertanyaan ini:"
        )
        st.pills("Contoh", EXAMPLE_QUESTIONS, key="main_pick", label_visibility="collapsed",
                 on_change=_on_pick, args=("main_pick",))

# ---------------------------------------------------------------
# Input
# ---------------------------------------------------------------
placeholder = "Ketik pertanyaan Anda…" + (" (atau rekam suara)" if VOICE_ON else "")
if VOICE_ON:
    user_input = st.chat_input(placeholder, accept_audio=True)
else:
    user_input = st.chat_input(placeholder)

prompt = None
if user_input is not None:
    if isinstance(user_input, str):
        prompt = user_input
    else:  # ChatInputValue (teks + audio)
        prompt = (user_input.get("text") or "").strip()
        audio = user_input.get("audio") if "audio" in user_input else None
        if audio is not None and not prompt:
            with st.spinner("🎤 Mentranskripsi suara…"):
                try:
                    prompt = transcribe(audio)
                except Exception as exc:  # ffmpeg / model tidak tersedia
                    st.error(f"Gagal mentranskripsi suara: {exc}")
                    prompt = None
            if prompt == "":
                st.warning("Suara tidak terdengar jelas. Silakan coba lagi.")
elif ss.pending_prompt:
    prompt, ss.pending_prompt = ss.pending_prompt, None

if prompt:
    now = datetime.now().strftime("%H:%M")
    ss.messages.append({"role": "user", "content": prompt, "time": now})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(prompt)

    reply = bot.reply(prompt, top_k=top_k, min_sim=min_sim, k=k, sentiment_threshold=senti_t)
    r = json.loads(json.dumps(reply.to_dict(), default=np_safe))
    msg = {"role": "assistant", "content": reply.text, "reply": r, "time": now}

    with st.chat_message("assistant", avatar="🤖"):
        if typing:
            def _stream(text=reply.text):
                for line in text.splitlines(keepends=True):
                    for word in line.split(" "):
                        yield word + (" " if not word.endswith("\n") else "")
                        time.sleep(0.012)
            st.write_stream(_stream())
            if r["kind"] in ("answer", "not_found"):
                render_badges(r)
                if show_details:
                    render_details(r)
        else:
            render_assistant(msg)
    ss.messages.append(msg)
