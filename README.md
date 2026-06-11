# LAPORAN PROYEK AKHIR
## Aplikasi Speech To Text & Text To Speech
### IFB-306 Pengenalan Ucapan & Teks ke Ucapan
**Institut Teknologi Nasional Bandung – Semester Genap 2025/2026**

---

## 1. Deskripsi Proyek

Aplikasi ini mengimplementasikan dua sistem utama:

1. **Speech To Text (STT)** – mengenali ucapan dari mikrofon dan mengubahnya menjadi teks
2. **Text To Speech (TTS)** – mengubah teks menjadi ucapan dengan konkatenasi audio rekaman

**Output target soal:**
> `"1+1=2 1+2=3 3+1=4 123 sayang semuanya"`

---

## 2. Dataset

### 2.1 Daftar Token

| Kategori | Token | Jumlah |
|---|---|---|
| Huruf Alfabet | a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y, z | 26 |
| Bilangan Asli | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 | 11 |
| Simbol Aritmatika | tambah (+), kurang (−), kali (×), bagi (÷), sama dengan (=) | 5 |
| Kata Khusus | sayang, semuanya | 2 |
| **Total** | | **44 token** |

### 2.2 Spesifikasi Rekaman

| Parameter | Nilai |
|---|---|
| Format file | WAV (PCM, 16-bit) |
| Sample Rate | 16.000 Hz |
| Channel | Mono (1 kanal) |
| Durasi per token | ±2 detik |
| Pengisi suara | Anggota kelompok (rekam sendiri) |

### 2.3 Struktur Folder Dataset

```
audio_dataset/
├── alphabet/
│   ├── a.wav
│   ├── b.wav
│   └── ... (s/d z.wav)
├── numbers/
│   ├── 0.wav
│   ├── 1.wav
│   └── ... (s/d 10.wav)
└── symbols/
    ├── tambah.wav
    ├── kurang.wav
    ├── kali.wav
    ├── bagi.wav
    └── sama dengan.wav
```

---

## 3. Arsitektur Sistem

```
┌────────────────────────────────────────────────────────────┐
│                    APLIKASI STT & TTS                      │
├────────────────────┬───────────────────────────────────────┤
│  SPEECH TO TEXT    │  TEXT TO SPEECH                       │
│                    │                                       │
│  Mikrofon          │  Input Teks                           │
│      ↓             │      ↓                                │
│  AudioRecorder     │  Tokenizer                            │
│      ↓             │      ↓                                │
│  Ekstraksi MFCC    │  Audio Map Lookup                     │
│      ↓             │      ↓                                │
│  DTW Matching      │  Konkatenasi WAV                      │
│      ↓             │      ↓                                │
│  Token Hasil       │  Playback / Simpan                    │
└────────────────────┴───────────────────────────────────────┘
              ↑                   ↑
      ┌───────────────────────────────────┐
      │          AUDIO DATASET            │
      │  alphabet/ | numbers/ | symbols/  │
      └───────────────────────────────────┘
```

---

## 4. Penjelasan Algoritma

### 4.1 Speech To Text – MFCC + DTW

#### A. Ekstraksi Fitur MFCC (Mel-Frequency Cepstral Coefficients)

MFCC adalah representasi fitur audio yang meniru cara telinga manusia memproses suara. Langkah-langkahnya:

```
Sinyal Audio
    ↓
1. Pre-emphasis Filter
   y[t] = x[t] - 0.97 × x[t-1]
   → Memperkuat frekuensi tinggi

    ↓
2. Framing
   Frame 25ms, hop 10ms
   → Memecah sinyal panjang menjadi potongan pendek

    ↓
3. Hamming Window
   w[n] = 0.54 - 0.46 × cos(2πn/(N-1))
   → Mengurangi efek tepi/batas frame

    ↓
4. FFT → Power Spectrum
   |X[k]|² = (NFFT=512 titik)

    ↓
5. Mel Filterbank (26 filter)
   f_mel = 2595 × log₁₀(1 + f_hz/700)
   → Skala Mel meniru persepsi pendengaran manusia

    ↓
6. Log Energi + DCT → 13 Koefisien MFCC
   Diambil 13 koefisien pertama

    ↓
Matriks MFCC: (n_frames × 13)
```

#### B. DTW (Dynamic Time Warping)

DTW mengukur kemiripan dua sekuens yang panjangnya berbeda (mis. ucapan lambat vs cepat).

```
Rumus jarak DTW:

DTW(i,j) = dist(i,j) + min(
    DTW(i-1, j),    ← horizontal
    DTW(i, j-1),    ← vertikal
    DTW(i-1, j-1)   ← diagonal
)

dist(i,j) = ||MFCC_input[i] - MFCC_template[j]||₂
```

**Normalisasi:** `DTW_final = DTW(n,m) / (n + m)`

Token dengan nilai DTW terkecil = hasil pengenalan.

---

### 4.2 Text To Speech – Konkatenasi Audio

```
Input teks: "1+1=2"

Step 1 – Tokenisasi:
  "1+1=2" → ["1", "+", "1", "=", "2"]

Step 2 – Lookup file WAV:
  "1"  → numbers/1.wav
  "+"  → symbols/tambah.wav
  "1"  → numbers/1.wav
  "="  → symbols/sama dengan.wav
  "2"  → numbers/2.wav

Step 3 – Konkatenasi PCM:
  PCM_total = PCM(1.wav) + silence(100ms) +
              PCM(tambah.wav) + silence(100ms) + ...

Step 4 – Playback / Simpan ke output_soal.wav
```

---

## 5. Cara Menjalankan

### 5.1 Instalasi

```bash
pip install -r requirements.txt
```

> **Catatan:** PyAudio memerlukan PortAudio. Di Windows gunakan:
> `pip install pipwin && pipwin install pyaudio`

### 5.2 Langkah Penggunaan

**Tahap 1 – Generate Dummy Dataset** (untuk tes awal):
```bash
python generate_dummy_dataset.py
```

**Tahap 2 – Rekam Suara Sendiri:**
```bash
python speech_app.py
```
Pilih menu **1 → Manajemen Dataset**, lalu rekam semua token.

**Tahap 3 – Demo Output Soal:**
Dari menu utama, pilih **4. Demo: Output Soal**

Aplikasi akan mengucapkan:
> *"satu tambah satu sama dengan dua, satu tambah dua sama dengan tiga, tiga tambah satu sama dengan empat, satu dua tiga, sayang semuanya"*

---

## 6. Cara Kerja Output Target Soal

Teks target: `"1+1=2 1+2=3 3+1=4 123 sayang semuanya"`

Tokenisasi dan mapping audio:

| Teks | Token | File Audio |
|------|-------|-----------|
| 1 | "1" | numbers/1.wav |
| + | "+" | symbols/tambah.wav |
| 1 | "1" | numbers/1.wav |
| = | "=" | symbols/sama dengan.wav |
| 2 | "2" | numbers/2.wav |
| (spasi) | — | silence 100ms |
| 1 | "1" | numbers/1.wav |
| + | "+" | symbols/tambah.wav |
| 2 | "2" | numbers/2.wav |
| = | "=" | symbols/sama dengan.wav |
| 3 | "3" | numbers/3.wav |
| (spasi) | — | silence 100ms |
| 3 | "3" | numbers/3.wav |
| + | "+" | symbols/tambah.wav |
| 1 | "1" | numbers/1.wav |
| = | "=" | symbols/sama dengan.wav |
| 4 | "4" | numbers/4.wav |
| (spasi) | — | silence 100ms |
| 1 | "1" | numbers/1.wav |
| 2 | "2" | numbers/2.wav |
| 3 | "3" | numbers/3.wav |
| (spasi) | — | silence 100ms |
| sayang | "sayang" | alphabet/s+a+y+a+n+g atau kata khusus |
| semuanya | "semuanya" | alphabet/s+... atau kata khusus |

---

## 7. Struktur File Proyek

```
speech_app/
│
├── speech_app.py              ← Aplikasi utama (STT + TTS)
├── generate_dummy_dataset.py  ← Generator dataset placeholder
├── requirements.txt           ← Daftar library Python
├── README.md                  ← Laporan ini
│
├── audio_dataset/             ← Dataset rekaman suara
│   ├── alphabet/              ← a.wav ... z.wav
│   ├── numbers/               ← 0.wav ... 10.wav
│   └── symbols/               ← tambah.wav, kurang.wav, dst.
│
├── recordings/                ← Hasil rekaman sementara
└── output/
    └── output_soal.wav        ← Hasil TTS output soal
```

---

## 8. Komponen Utama (Kelas)

| Kelas | Fungsi |
|---|---|
| `AudioRecorder` | Rekam audio dari mikrofon, simpan .wav |
| `SpeechToText` | Ekstraksi MFCC + pencocokan DTW |
| `TextToSpeech` | Tokenisasi teks + konkatenasi audio |
| `DatasetManager` | Kelola perekaman dataset |

---

## 9. Referensi

1. Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition. *IEEE Transactions on Acoustics, Speech, and Signal Processing*.
2. Sakoe, H., & Chiba, S. (1978). Dynamic programming algorithm optimization for spoken word recognition. *IEEE Transactions on Acoustics, Speech, and Signal Processing*.
3. Rabiner, L., & Juang, B. H. (1993). *Fundamentals of Speech Recognition*. Prentice Hall.
4. Jurafsky, D., & Martin, J. H. (2023). *Speech and Language Processing* (3rd ed.). Stanford.
