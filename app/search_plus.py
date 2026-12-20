"""
Versi CLI (terminal) dari Chatbot Akademik STKI.
Antarmuka utama kini Streamlit:  streamlit run streamlit_app.py

Logika pencarian, klasifikasi, sentimen, dan ringkasan diambil dari
src/engine.py agar hasil CLI dan Streamlit identik.
"""
import os
import sys
import warnings

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
warnings.filterwarnings("ignore")

try:  # input suara opsional (pip install SpeechRecognition pyaudio)
    import speech_recognition as sr
    VOICE_AVAILABLE = True
except ImportError:
    VOICE_AVAILABLE = False

from src.engine import AcademicChatbot  # noqa: E402

BLUE, GREEN, YELLOW, RED = "\033[94m", "\033[92m", "\033[93m", "\033[91m"
BOLD, CYAN, MAGENTA, END = "\033[1m", "\033[96m", "\033[95m", "\033[0m"
SENTI_COLOR = {"Positif": GREEN, "Negatif": RED, "Netral": BLUE}


def listen_voice():
    if not VOICE_AVAILABLE:
        print(f"{RED}Modul SpeechRecognition belum terpasang.{END}")
        return ""
    rec = sr.Recognizer()
    with sr.Microphone() as source:
        print(f"{YELLOW}🎤 Mendengarkan... Silakan bicara.{END}")
        rec.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = rec.listen(source, timeout=4)
            return rec.recognize_google(audio, language="id-ID")
        except Exception:
            return ""


def strip_md(text):
    return text.replace("**", "").replace("`", "").replace("_", "")


def main():
    os.system("cls" if os.name == "nt" else "clear")
    print(f"{BLUE}{BOLD}" + "=" * 65)
    print("   CHATBOT AKADEMIK STKI (SEARCH + CLASSIFY + SENTIMENT)")
    print("=" * 65 + f"{END}\n")
    print(f"{YELLOW}⏳ Memuat dataset & melatih model...{END}")
    bot = AcademicChatbot()
    print(f"{GREEN}✅ Siap! ({len(bot.df)} dokumen terindeks){END}\n")

    counter = 1
    while True:
        print(f"{CYAN}{BOLD}[ Sesi #{counter} ]{END}  ketik 'v' untuk suara, 'q' untuk keluar")
        try:
            query = input(f"{BLUE}{BOLD}Anda ❯ {END}").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in {"exit", "keluar", "q"}:
            break
        if query.lower() == "v":
            query = listen_voice()
            if not query:
                print(f"{RED}Suara tidak terdengar.{END}")
                continue
            print(f"{BLUE}Suara terdeteksi: {query}{END}")
        if not query:
            continue

        r = bot.reply(query)
        s = r.sentiment
        if s:
            c = SENTI_COLOR.get(s["final_label"], BLUE)
            print(f"\n{BOLD}📊 ANALISIS:{END} sentimen {c}{s['final_label']}{END} "
                  f"(skor {s['final_score']:+.2f})", end="")
            if r.category:
                print(f" | kategori {MAGENTA}{r.category}{END} ({r.category_conf:.0%})", end="")
            print()
        print(f"\n{GREEN}{BOLD}🤖 Bot:{END} {strip_md(r.text)}")
        if r.hits:
            print(f"\n{CYAN}{BOLD}📚 Dokumen terkait:{END}")
            for h in r.hits:
                bar = "█" * int(h["score"] * 20) + "░" * (20 - int(h["score"] * 20))
                print(f"{h['rank']}. {BLUE}{h['doc_id']}{END} [{h['label']}] {bar} {h['score']:.3f}")
        print("─" * 65 + "\n")
        counter += 1
    print(f"\n{YELLOW}Sampai jumpa!{END}")


if __name__ == "__main__":
    main()
