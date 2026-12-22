# Deteksi Ujaran Kebencian & Bahasa Kasar pada Tweet Berbahasa Indonesia — Project UAS NLP

**Anak Agung Istri Bintang Pradnyadewi · 2313231008 · IF23A**
Pemrosesan Bahasa Alami (MKP04) · Dosen: I Made Anom Mahartha Dinata, S.Kom., M.Kom.
Program Studi Informatika, FST, UHN I Gusti Bagus Sugriwa Denpasar

Kelanjutan proyek UTS (data + preprocessing + TF-IDF) menjadi pipeline NLP lengkap:
**offline** (pelatihan, evaluasi, penyimpanan model) dan **online** (aplikasi Streamlit dengan validasi, log anonim, dan umpan balik), ditambah satu siklus perbaikan model (v1 → v2).

- **Pengguna:** moderator konten / pengelola akun media sosial instansi
- **Input:** satu tweet berbahasa Indonesia (boleh alay, emoji, @mention)
- **Output:** `bersih`, `kasar` (makian tanpa menyerang), atau `ujaran_kebencian` + probabilitas tiap kelas

> ⚠️ Data memuat kata kasar dan ujaran kebencian asli; dipakai hanya untuk riset/akademik.

## Hasil singkat

| Model | Klasifier | Macro-F1 test (1.291 tweet) | Macro-F1 data uji baru (36 input gaya pengguna) |
|---|---|---|---|
| v1 (aturan UTS) | TF-IDF + Linear SVM (C=0,25, terkalibrasi) | 0,7932 | 0,8550 (31/36) |
| v2 (setelah umpan balik) | sama, preprocessing v2 + 5 koreksi | **0,7976** | **0,8879 (32/36)** |

Baseline TF-IDF + Logistic Regression (C=2): macro-F1 validation 0,8124, test 0,7918. Linear SVM (C=0,25) dipilih karena unggul di validation (0,8186).
Split dan fitur identik dengan UTS: 12.910 tweet (10.328 / 1.291 / 1.291), 27.467 fitur TF-IDF.
Waktu respons pipeline online (validasi → inferensi), 300 tweet: rata-rata ±3 ms, p95 < 4 ms.

## Struktur repositori

```
├── app.py                       # aplikasi ONLINE (Streamlit)
├── requirements.txt             # dependensi + versi persis
├── src/
│   ├── preprocess.py            # aturan preprocessing v1 (disalin dari notebook UTS) & v2 (perbaikan)
│   ├── data.py                  # label 3 kelas, dedup, split 80/10/10 seed 42
│   ├── train.py                 # pipeline OFFLINE: TF-IDF, LogReg vs SVM, evaluasi, simpan model
│   ├── evaluate.py              # perbandingan v1/v2, analisis kesalahan, waktu respons
│   ├── inference.py             # Predictor: muat model, validasi, anonimisasi, prediksi, log, umpan balik
│   └── export_web.py            # ekspor model ke JSON untuk aplikasi web
├── notebooks/
│   ├── 01_pipeline_offline.ipynb   # menjalankan seluruh tahap offline (sudah berisi output)
│   └── 02_pipeline_online.ipynb    # memuat model & memprediksi input baru tanpa pelatihan
├── models/
│   ├── v1/  model.joblib, label_map.json, config.json
│   └── v2/  model.joblib, label_map.json, config.json   # versi yang dipakai demo akhir
├── data/
│   ├── raw/                     # re_dataset.csv & new_kamusalay.csv (Ibrohim & Budi, 2019)
│   ├── processed/               # train/val/test.csv, split_indices.json
│   ├── feedback/koreksi_siklus1_v1.csv   # koreksi dari log v1 yang dipakai melatih v2
│   └── uji_baru.csv             # 36 input baru gaya pengguna (emoji asli, @mention, angka pengganti huruf)
├── results/                     # hasil_evaluasi.csv, confusion matrix, pemilihan_validation.csv,
│                                #   kesalahan_test.csv, perbandingan_v1_v2.csv, ablasi_v2.csv, waktu_respons.csv
├── logs/
│   ├── log_demo.csv             # log anonim sesi demo aplikasi (waktu respons, prediksi, umpan balik)
│   └── feedback_corrections.csv # semua koreksi pengguna (bahan siklus berikutnya)
├── tests/parity_test.py|.js     # uji kesamaan aplikasi web vs Python
└── docs/                        # aplikasi web GitHub Pages (index.html, nlp.js, model/*.json),
                                 #   diagram pipeline & tangkapan layar aplikasi
```

### Fungsi berkas model
| Berkas | Isi |
|---|---|
| `model.joblib` | `sklearn.Pipeline`: TfidfVectorizer (di-fit hanya pada train) + LinearSVC terkalibrasi (sigmoid) |
| `label_map.json` | `0 = bersih`, `1 = kasar`, `2 = ujaran_kebencian` |
| `config.json` | versi model & preprocessing, langkah preprocessing, parameter TF-IDF, C, seed, ukuran split, skor test, versi pustaka |

Ukuran tiap model ±850 KB, jadi disimpan sebagai berkas biasa (tanpa Git LFS).

## Aplikasi online

Aplikasi tersedia dalam dua bentuk yang memakai model, aturan preprocessing, validasi, dan format log yang sama:

| Bentuk | Cara membuka | Catatan |
|---|---|---|
| **Web (GitHub Pages)** | `https://bintangdewi.github.io/deteksi-ujaran-kebencian-nlp/` | Berjalan di browser tanpa server. Model diekspor ke `docs/model/*.json` oleh `src/export_web.py`. Log & koreksi tersimpan di browser dan bisa diunduh sebagai CSV |
| **Streamlit (lokal)** | `streamlit run app.py` | Log langsung ditulis ke `logs/log_demo.csv` |

Kesamaan versi web dengan Python diuji pada 1.351 teks (test + data uji baru + log + kasus khusus):
label 100% sama, teks hasil preprocessing 100% sama, selisih probabilitas maksimum 0,0001 (pembulatan):
```bash
python tests/parity_test.py && node tests/parity_test.js
```

### Mengaktifkan GitHub Pages
1. Push repositori ke GitHub (lihat perintah di bawah).
2. Di GitHub: **Settings → Pages → Build and deployment → Source: Deploy from a branch**.
3. Pilih branch **main** dan folder **/docs**, lalu **Save**.
4. Tunggu ±1 menit; alamatnya muncul di halaman yang sama: `https://bintangdewi.github.io/deteksi-ujaran-kebencian-nlp/`.

Jika model dilatih ulang, jalankan `python src/export_web.py` lalu push lagi agar versi web ikut diperbarui.

## Cara menjalankan

```bash
# unggah pertama kali (dari folder hasil ekstrak zip):
git init && git add . && git commit -m "Pipeline offline-online, model v1 dan v2"
git branch -M main && git tag model-v1 && git tag model-v2
git remote add origin https://github.com/bintangdewi/deteksi-ujaran-kebencian-nlp.git
git push -u origin main --tags

# memakai repositori:
git clone https://github.com/bintangdewi/deteksi-ujaran-kebencian-nlp.git
cd deteksi-ujaran-kebencian-nlp
pip install -r requirements.txt        # gunakan versi yang sama agar model.joblib termuat
```

**Online, versi web di komputer sendiri:** `cd docs && python -m http.server 8000`, lalu buka http://localhost:8000

**Online, versi Streamlit (tanpa melatih ulang):**
```bash
streamlit run app.py                    # buka http://localhost:8501, pilih versi model di sidebar
python src/inference.py v2 "@rudi dasar t0l0l, otak lu dimana sih 🤬"   # satu prediksi dari terminal
```

**Offline (melatih ulang dari awal, ±30 detik):**
```bash
python src/data.py                                                          # split + data/processed
python src/train.py --version v1
python src/train.py --version v2 --feedback data/feedback/koreksi_siklus1_v1.csv
python src/evaluate.py
```
Atau jalankan `notebooks/01_pipeline_offline.ipynb` dari atas ke bawah (juga di Google Colab setelah clone).

### Contoh input dan output (model v2)

| Input | Output |
|---|---|
| `@rudi dasar t0l0l, otak lu dimana sih 🤬` | `ujaran_kebencian` (0,99) |
| `kampret 😂😂 ada ada aja kelakuan kucingku` | `kasar` (0,74) — v1 salah: `ujaran_kebencian` |
| `selamat pagi semua, jangan lupa sarapan ☀️` | `bersih` |
| *(kosong / hanya spasi)* | ditolak: "Input kosong. Masukkan satu tweet." |

## Siklus umpan balik (v1 → v2)

1. Sesi demo dengan model **v1** → 5 prediksi ditandai *salah* oleh pengguna (`logs/log_demo.csv`).
2. Pemeriksaan kegagalan: emoji yang diketik pengguna (Unicode asli) **terbuang**, padahal di data latih emoji tertulis sebagai byte teks dan menjadi token `emoji` → beda perlakuan offline vs online. Kata dengan angka pengganti huruf (`j4nc0k`) tidak dikenal model.
3. Perbaikan offline (`preprocess.py` v2): emoji Unicode & byte → `emoji_<kelompok>` (tertawa, marah, sedih, ...), normalisasi angka pengganti huruf, + 5 koreksi dimasukkan ke train (dicek tidak bocor ke val/test/uji baru).
4. Model **v2** dilatih ulang, konfigurasi dipilih lagi di validation, lalu dimuat di aplikasi (sidebar → v2).

Versi model yang dipakai demo dicatat lewat tag git: `model-v1` dan `model-v2`.

## Sumber & lisensi
- Dataset & kamus alay: Ibrohim, M. O., & Budi, I. (2019). *Multi-label hate speech and abusive language detection in Indonesian Twitter.* ALW3. Repositori `okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection`, lisensi **CC BY-NC-SA 4.0** — hanya untuk penggunaan nonkomersial; model turunan di repo ini mengikuti lisensi yang sama.
- Pustaka: scikit-learn, pandas, numpy, scipy, joblib, matplotlib, Streamlit.
- Model dilatih sendiri (tanpa model pretrained). Bantuan AI: Claude (Anthropic) untuk penulisan kode dan draf laporan; diverifikasi penulis dengan menjalankan ulang notebook dan aplikasi.
- Log tidak memuat identitas: @username, tautan, email, dan angka ≥ 8 digit disamarkan sebelum disimpan.
