# Sistem Temu Kembali Informasi (STKI)

**Advanced Information Retrieval System: Classification, Clustering, & Sentiment Analysis**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chatbot-akademik-stki.streamlit.app/)

🌐 **Demo aplikasi:** https://chatbot-akademik-stki.streamlit.app/

---

- **Nama** : Muhamad Aziz Zahrul Zamzami
- **Mata Kuliah** : Sistem Temu Kembali Informasi

---

## 📋 Deskripsi Proyek
Proyek ini adalah implementasi sistem STKI komprehensif yang tidak hanya menangani pencarian dokumen (*Retrieval*), tetapi juga mencakup analisis teks tingkat lanjut. Sistem dibangun dengan arsitektur modular yang memisahkan proses preprocessing, vektorisasi, dan model machine learning.

Seluruh fitur dikemas dalam **Chatbot Akademik** berbasis web (**Streamlit**) yang menjawab pertanyaan seputar perkuliahan daring. Jawaban disusun hanya dari dokumen di basis pengetahuan dan mencantumkan ID dokumen sumbernya. Jika tidak ada dokumen yang relevan, chatbot menyatakannya alih-alih mengarang jawaban.

Fitur unggulan meliputi **Klasifikasi Otomatis (KNN)**, **Pengelompokan Dokumen (K-Means)**, **Peringkasan Teks**, dan **Analisis Sentimen** mendalam.

---

## 📂 Struktur Folder Proyek
```
chatbot-akademik-stki/
├─ streamlit_app.py             # Titik masuk aplikasi web Streamlit
├─ ui/                          # Halaman antarmuka Streamlit
│  ├─ page_chat.py              # Halaman chatbot
│  ├─ page_evaluasi.py          # Dashboard evaluasi model
│  ├─ page_clustering.py        # Visualisasi clustering topik
│  ├─ page_dataset.py           # Penjelajah dataset & info proyek
│  └─ shared.py                 # Cache model, grafik, input suara
│
├─ data/
│  ├─ ir_docs/docs.csv          # Dataset dokumen utama untuk pencarian (80 dokumen)
│  └─ sentiment.csv             # Dataset berlabel untuk analisis sentimen (214 kalimat)
│
├─ src/
│  ├─ engine.py                 # Mesin chatbot terpadu (dipakai web & CLI)
│  ├─ preprocess.py             # Cleaning, Stemming (Sastrawi), Stopword Removal
│  ├─ vectorize.py              # Konversi teks ke vektor (TF-IDF)
│  ├─ knn_classifier.py         # Algoritma klasifikasi Supervised (KNN)
│  ├─ kmeans_cluster.py         # Algoritma clustering Unsupervised (K-Means)
│  ├─ feature_selection.py      # Seleksi fitur (DF Threshold / Chi-Square)
│  ├─ summarizer.py             # Modul peringkasan teks otomatis
│  ├─ sentiment.py              # Model sentimen hybrid (Lexicon + Naive Bayes)
│  ├─ sentiment_analysis.py     # Skrip evaluasi sentimen
│  ├─ evaluation.py             # Evaluasi retrieval, KNN, dan sentimen
│  └─ eval_metrics.py           # Perhitungan Accuracy, F1, Confusion Matrix
│
├─ app/
│  ├─ classify.py               # Script terminal untuk menjalankan Klasifikasi
│  ├─ cluster.py                # Script terminal untuk menjalankan Clustering
│  └─ search_plus.py            # Chatbot versi terminal
│
├─ .streamlit/config.toml       # Tema & palet grafik aplikasi
├─ requirements.txt             # Daftar dependensi library Python
└─ requirements-voice.txt       # Dependensi opsional untuk input suara
```

---

## 🛠️ Komponen & Algoritma Utama

### 1. Information Retrieval & Search
- **Vector Space Model:** Menggunakan pembobotan TF-IDF.
- **Similarity:** Menggunakan Cosine Similarity untuk perankingan dokumen, dengan ambang kemiripan minimum agar dokumen yang tidak relevan tidak ditampilkan.
- **Feature Selection:** Modul `feature_selection.py` menyediakan DF Threshold dan Chi-Square untuk eksperimen; pipeline aplikasi saat ini memakai seluruh fitur TF-IDF.

### 2. Machine Learning Modules
- **Klasifikasi (KNN):** Memprediksi kategori pertanyaan/dokumen baru berdasarkan tetangga terdekat (`knn_classifier.py`). Memakai k = 9 (terbaik pada 5-fold cross-validation) dan memberi label *Di luar topik* bila query tidak mirip dengan dokumen mana pun.
- **Clustering (K-Means):** Mengelompokkan dokumen berdasarkan kemiripan topik tanpa label (`kmeans_cluster.py`).

### 3. Natural Language Processing (NLP)
- **Sentiment Analysis:** Model hybrid di `sentiment.py`: **Lexicon** dengan penanganan negasi (mis. "tidak bagus" → negatif) digabung dengan **Naive Bayes** yang dilatih dari `data/sentiment.csv`. Hasilnya Positif, Negatif, atau Netral. Evaluasinya dijalankan melalui `src/sentiment_analysis.py`.
- **Summarization:** Menyusun ringkasan jawaban dari beberapa dokumen hasil pencarian dengan *Maximal Marginal Relevance* (MMR), sehingga kalimat yang dipilih relevan dan tidak saling mengulang.

---

## 🚀 Cara Menjalankan Program

### 1. Instalasi Dependensi
Pastikan Python sudah terinstal (diuji pada Python 3.13), lalu jalankan dari folder proyek:

```bash
python -m pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi Web (Streamlit)

```bash
python -m streamlit run streamlit_app.py
```

Buka http://localhost:8501 di browser, atau gunakan versi online di https://chatbot-akademik-stki.streamlit.app/.

Aplikasi terdiri dari 4 halaman: **Chatbot**, **Evaluasi**, **Clustering Topik**, dan **Dataset & Tentang**.

### 3. Menjalankan Modul via Terminal
**A. Mode Pencarian (Chatbot terminal):**
```bash
python app/search_plus.py
```

**B. Mode Klasifikasi (KNN):**
```bash
python app/classify.py
```

**C. Mode Clustering (K-Means):**
```bash
python app/cluster.py
```

**D. Pengujian Analisis Sentimen:** Jika ingin menguji modul sentimen secara terpisah:
```bash
python src/sentiment_analysis.py
```

---

## 📊 Evaluasi & Metrik
Sistem dievaluasi menggunakan modul `evaluation.py` dengan Stratified 5-Fold Cross-Validation. Hasil lengkapnya dapat dilihat di halaman **Evaluasi** pada aplikasi.

| Komponen | Metrik | Hasil |
|---|---|---|
| Information Retrieval | Precision@5 · Precision@10 · R-Precision · MAP | 0,575 · 0,516 · 0,422 · 0,460 |
| Klasifikasi (KNN, k = 9) | Accuracy · F1-Score (Macro) | 0,775 · 0,759 |
| Sentimen (Naive Bayes) | Accuracy · F1-Score (Macro) | 0,879 · 0,879 |
| Sentimen (Hybrid, dipakai chatbot) | Accuracy · F1-Score (Macro) | 0,771 · 0,861 |
| Clustering (K-Means, k = 7) | Silhouette Score · Adjusted Rand Index | 0,029 · 0,165 |

Catatan:
- Evaluasi retrieval memakai label kategori dokumen sebagai acuan relevansi (*leave-one-out*), karena dataset tidak memiliki penilaian relevansi manual.
- Model sentimen hybrid menjawab *Netral* pada 21% data uji (dihitung salah karena label data hanya Positif/Negatif). Saat memutuskan Positif/Negatif, akurasinya 97,6%.
- Silhouette Score yang rendah di semua k (< 0,05) disebabkan dokumen yang sangat pendek (5–9 kata).
