# 🎓 Chatbot Akademik STKI — versi Streamlit

Chatbot berbasis *Information Retrieval* untuk pertanyaan seputar perkuliahan daring:
pencarian dokumen (TF-IDF + cosine), klasifikasi topik (KNN), analisis sentimen
(Lexicon + Naive Bayes), dan ringkasan ekstraktif (MMR). Jawaban **hanya** disusun dari
80 dokumen basis pengetahuan, lengkap dengan ID dokumen sumbernya.

UAS Sistem Temu Kembali Informasi — Muhamad Aziz Zahrul Zamzami (A11.2023.15156).

## 🚀 Menjalankan

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Buka `http://localhost:8501`. Pemuatan pertama ±10 detik (stemming Sastrawi untuk melatih
model sentimen), sesudahnya di-cache.

Input suara (opsional): `pip install -r requirements-voice.txt` + pasang `ffmpeg`.
Tombol mikrofon muncul otomatis di kolom chat bila paket `whisper` terdeteksi.

Versi terminal tetap tersedia: `python app/search_plus.py`, `python app/classify.py`,
`python app/cluster.py`, `python src/sentiment_analysis.py`.

## 🖥️ Halaman aplikasi

| Halaman | Isi |
|---|---|
| **Chatbot** | Percakapan, badge topik/sentimen, detail analisis (dokumen + skor, sentimen, preprocessing), contoh pertanyaan, unduh percakapan, pengaturan top-k / ambang / k KNN |
| **Evaluasi** | Retrieval (P@5, P@10, R-Precision, MAP), kurva akurasi KNN vs k + confusion matrix, perbandingan Lexicon/NB/Hybrid + uji kalimat sendiri |
| **Clustering Topik** | Silhouette vs k, ARI terhadap label asli, heatmap cluster × kategori, kata kunci & dokumen representatif |
| **Dataset & Tentang** | Penjelajah `docs.csv` & `sentiment.csv`, alur kerja sistem |

## 🛠️ Perbaikan bug (terverifikasi dengan menjalankan kode asli)

| # | Masalah pada kode asli | Bukti | Perbaikan |
|---|---|---|---|
| 1 | Lexicon sentimen dicocokkan **setelah** stemming, padahal kamusnya berisi kata berimbuhan | 8 kata tak pernah cocok: `membantu`→`bantu`, `bermanfaat`→`manfaat`, `gangguan`→`ganggu`, `lemot`→`lot`, dst. | Pencocokan bentuk asli + akar kata yang aman |
| 2 | Kata `tidak` terbuang sebagai stopword → negasi hilang | "Wifi kampus tidak bagus" terbaca **Positif** | Negasi dipertahankan & membalik polaritas |
| 3 | Model Naive Bayes dilatih dari **10 kalimat dummy**; `sentiment.csv` (214 baris) tidak dipakai aplikasi | "jadwal ujian akhir semester" → Negatif; label Netral tak pernah muncul | NB dilatih dari `sentiment.csv`; skor gabungan dengan zona Netral |
| 4 | "Baseline Lexicon" di `sentiment_analysis.py` sebenarnya memanggil model ML dummy | Akurasi yang dilaporkan 0,621; lexicon sesungguhnya 0,346 | Evaluasi memanggil fungsi lexicon yang benar |
| 5 | TF-IDF di-fit pada seluruh data sebelum split | kebocoran data | 5-fold CV, vectorizer di-fit per fold |
| 6 | KNN menebak label untuk query di luar topik | "resep nasi goreng enak" → **Platform** (semua similarity 0) | Label "Di luar topik" + chatbot menolak mengarang jawaban |
| 7 | `k=3` diberi komentar "k terbaik" tanpa uji | CV: k=3 akurasi 0,612; k=9 akurasi 0,775 | Default k=9, bisa diubah di sidebar |
| 8 | `get_top_docs_per_cluster` menghitung variansi vektor itu sendiri, bukan jarak ke centroid | — | Jarak Euclidean ke centroid cluster |
| 9 | `app/cluster.py` & `app/classify.py` memakai path relatif | gagal bila tidak dijalankan dari root | Path absolut berbasis lokasi file |
| 10 | "Ringkasan AI" = kalimat pertama dokumen #1 (dokumen hanya 1 kalimat → identik) | — | Ringkasan ekstraktif MMR dari beberapa dokumen |
| 11 | `requirements.txt` mencantumkan gradio & whisper, tapi `search_plus.py` memakai `speech_recognition` | — | Dependensi dirapikan; suara jadi opsional |

## 📊 Hasil evaluasi (dihitung ulang, 5-fold CV)

| Komponen | Sebelum | Sesudah |
|---|---|---|
| Sentimen – Lexicon | 0,346 akurasi (seluruh data) | 0,509 (sisanya dijawab Netral) |
| Sentimen – ML | 0,621 (model dummy, seluruh data) | Naive Bayes 0,879 |
| Sentimen – Hybrid (dipakai chatbot) | — | 0,771 akurasi; **97,6% saat memutuskan**; 21% Netral |
| KNN | k=3: 0,612 | k=9: 0,775 (macro-F1 0,759) |
| Retrieval (proksi LOO) | P@5 0,575 · MAP 0,460 | tidak berubah — konfigurasi TF-IDF asli tetap yang terbaik dari 3 yang diuji |

Hybrid sengaja berhati-hati: dataset sentimen hanya punya label Positif/Negatif, sehingga
tanpa zona Netral model akan menganggap pertanyaan biasa sebagai keluhan. Pada 15 pertanyaan
netral buatan (uji kewajaran, bukan dataset resmi) 11 di antaranya terbaca Netral.

## ⚠️ Keterbatasan

- Basis pengetahuan hanya 80 kalimat pendek; chatbot tidak bisa menjawab di luar itu (dan memang dirancang untuk menolak, bukan mengarang).
- Evaluasi retrieval memakai label kategori sebagai proksi relevansi.
- Silhouette K-Means < 0,05 di semua k: cluster pada teks sependek ini lemah.
- Untuk sentimen yang lebih baik, tambahkan data berlabel **Netral** ke `data/sentiment.csv`.
- Jalur input suara (Whisper) sudah ditulis tetapi belum diuji end-to-end; jalur teks sudah diuji penuh.

## 📂 Struktur

```
streamlit_app.py        # titik masuk Streamlit (navigasi halaman)
ui/                     # halaman: chat, evaluasi, clustering, dataset + komponen bersama
src/engine.py           # mesin chatbot terpadu (dipakai Streamlit & CLI)
src/                    # preprocess, vectorize, knn, kmeans, sentiment, summarizer, evaluation
app/                    # skrip CLI lama (sudah diperbaiki)
data/                   # docs.csv (80 dokumen, 4 kategori) & sentiment.csv (214 kalimat)
.streamlit/config.toml  # tema & palet grafik (terang/gelap)
```
