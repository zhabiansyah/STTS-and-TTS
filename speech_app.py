"""
=============================================================
Aplikasi Speech To Text & Text To Speech
Mata Kuliah: IFB-306 Pengenalan Ucapan & Teks ke Ucapan
Institut Teknologi Nasional Bandung - Semester Genap 2025/2026
=============================================================

Fitur:
  - Speech To Text (STT): mengenali ucapan dari mikrofon
  - Text To Speech (TTS): mengubah teks menjadi suara
  - Dataset: Huruf Alfabet (a-z), Bilangan (0-10), Simbol Aritmatika (+,-,*,:)
  - Output target: "1+1=2 1+2=3 3+1=4 123 sayang semuanya"
"""

import os
import sys
import time
import wave
import json
import struct
import pyaudio
import threading
import numpy as np
from pathlib import Path

# ─── Cek dan install dependensi jika belum ada ───────────────────────────────
def check_and_install(package, import_name=None):
    import importlib
    name = import_name or package
    try:
        importlib.import_module(name)
    except ImportError:
        print(f"[SETUP] Menginstall {package}...")
        os.system(f"{sys.executable} -m pip install {package} -q")

# ─── Konstanta Path ───────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
DATASET_DIR   = BASE_DIR / "audio_dataset"
ALPHA_DIR     = DATASET_DIR / "alphabet"
NUM_DIR       = DATASET_DIR / "numbers"
SYM_DIR       = DATASET_DIR / "symbols"
RECORD_DIR    = BASE_DIR / "recordings"
OUTPUT_DIR    = BASE_DIR / "output"

for d in [ALPHA_DIR, NUM_DIR, SYM_DIR, RECORD_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Parameter Audio ─────────────────────────────────────────────────────────
SAMPLE_RATE   = 16000   # Hz – standar speech recognition
CHANNELS      = 1       # mono
CHUNK         = 1024    # frame per buffer
FORMAT        = pyaudio.paInt16
RECORD_SEC    = 2       # durasi rekam per token (detik)
SILENCE_THRESH= 500     # threshold amplitudo dianggap hening

# ─── Pemetaan Dataset ─────────────────────────────────────────────────────────
ALPHABET = list("abcdefghijklmnopqrstuvwxyz")
NUMBERS  = [str(i) for i in range(11)]          # "0" s.d. "10"
SYMBOLS  = {"+": "tambah", "-": "kurang",
            "*": "kali",   ":": "bagi",  "=": "sama dengan"}

# Seluruh token yang dikenali sistem
ALL_TOKENS = (
    ALPHABET +
    NUMBERS  +
    list(SYMBOLS.keys()) +
    list(SYMBOLS.values()) +
    ["sayang", "semuanya"]
)

# ─── Target Output Soal ───────────────────────────────────────────────────────
TARGET_TEXT = "1+1=2 1+2=3 3+1=4 123 sayang semuanya"

# ═════════════════════════════════════════════════════════════════════════════
#  BAGIAN 1 – PEREKAMAN AUDIO (untuk dataset / input mikrofon)
# ═════════════════════════════════════════════════════════════════════════════

class AudioRecorder:
    """Merekam audio dari mikrofon dan menyimpannya sebagai file .wav"""

    def __init__(self):
        self.pa = pyaudio.PyAudio()

    def _open_stream(self):
        return self.pa.open(
            format=FORMAT, channels=CHANNELS,
            rate=SAMPLE_RATE, input=True,
            frames_per_buffer=CHUNK
        )

    def record(self, duration: float, path: Path) -> Path:
        """Rekam selama `duration` detik, simpan ke `path`."""
        print(f"  🎙️  Merekam {duration}s → {path.name} ...", end=" ", flush=True)
        stream = self._open_stream()
        frames = []
        n_chunks = int(SAMPLE_RATE / CHUNK * duration)
        for _ in range(n_chunks):
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(data)
        stream.stop_stream()
        stream.close()
        self._save_wav(frames, path)
        print("✓")
        return path

    def _save_wav(self, frames: list, path: Path):
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(self.pa.get_sample_size(FORMAT))
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b"".join(frames))

    def listen_once(self, max_seconds: float = 5.0) -> bytes:
        """
        Dengarkan mikrofon hingga ada suara, lalu rekam sampai hening.
        Dipakai untuk mode Speech-To-Text real-time.
        """
        stream = self._open_stream()
        print("  🎤 Mendengarkan... (bicara sekarang)", end=" ", flush=True)
        frames = []
        silent_chunks = 0
        speaking = False
        start = time.time()

        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            amp = max(struct.unpack(f"{CHUNK}h", data))

            if amp > SILENCE_THRESH:
                speaking = True
                silent_chunks = 0
                frames.append(data)
            elif speaking:
                frames.append(data)
                silent_chunks += 1
                # henti setelah ~0.8 detik hening
                if silent_chunks > int(SAMPLE_RATE / CHUNK * 0.8):
                    break

            if time.time() - start > max_seconds:
                break

        stream.stop_stream()
        stream.close()
        print("✓")
        return b"".join(frames)

    def close(self):
        self.pa.terminate()


# ═════════════════════════════════════════════════════════════════════════════
#  BAGIAN 2 – SPEECH TO TEXT (STT)
# ═════════════════════════════════════════════════════════════════════════════

class SpeechToText:
    """
    Speech-To-Text menggunakan pendekatan DTW (Dynamic Time Warping)
    untuk mencocokkan audio input dengan dataset rekaman.

    Algoritma:
      1. Ekstrak fitur MFCC dari audio input
      2. Bandingkan dengan MFCC setiap token dalam dataset (DTW distance)
      3. Token dengan jarak DTW terkecil = hasil pengenalan
    """

    def __init__(self, dataset_dir: Path):
        self.dataset_dir = dataset_dir
        self.templates: dict[str, np.ndarray] = {}
        self._load_templates()

    # ── Ekstraksi Fitur MFCC ──────────────────────────────────────────────────
    def _extract_mfcc(self, audio_bytes: bytes,
                      n_mfcc: int = 13) -> np.ndarray:
        """
        Hitung MFCC (Mel-Frequency Cepstral Coefficients) secara manual.
        Langkah: pre-emphasis → framing → windowing → FFT → Mel filterbank → DCT
        """
        # Konversi bytes ke float array
        samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        samples /= 32768.0  # normalisasi ke [-1, 1]

        # Pre-emphasis filter: y[t] = x[t] - 0.97*x[t-1]
        emphasized = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])

        # Framing: bagi sinyal ke frame 25ms dengan hop 10ms
        frame_len   = int(0.025 * SAMPLE_RATE)   # 400 sampel
        frame_step  = int(0.010 * SAMPLE_RATE)   # 160 sampel
        n_frames    = 1 + (len(emphasized) - frame_len) // frame_step
        if n_frames <= 0:
            return np.zeros((1, n_mfcc))

        indices = (
            np.arange(frame_len)[None, :] +
            np.arange(n_frames)[:, None] * frame_step
        )
        frames = emphasized[indices]

        # Hamming window
        frames *= np.hamming(frame_len)

        # Power spectrum via FFT
        NFFT      = 512
        mag_spec  = np.abs(np.fft.rfft(frames, NFFT)) ** 2

        # Mel filterbank (26 filter)
        n_filters = 26
        low_mel   = self._hz_to_mel(0)
        high_mel  = self._hz_to_mel(SAMPLE_RATE / 2)
        mel_pts   = np.linspace(low_mel, high_mel, n_filters + 2)
        hz_pts    = self._mel_to_hz(mel_pts)
        bin_pts   = np.floor((NFFT + 1) * hz_pts / SAMPLE_RATE).astype(int)

        fbank = np.zeros((n_filters, NFFT // 2 + 1))
        for m in range(1, n_filters + 1):
            lo, ctr, hi = bin_pts[m-1], bin_pts[m], bin_pts[m+1]
            for k in range(lo, ctr):
                fbank[m-1, k] = (k - lo) / (ctr - lo + 1e-10)
            for k in range(ctr, hi):
                fbank[m-1, k] = (hi - k) / (hi - ctr + 1e-10)

        filter_banks = mag_spec @ fbank.T
        filter_banks = np.where(filter_banks == 0, 1e-10, filter_banks)
        filter_banks = 20 * np.log10(filter_banks)  # dB

        # DCT → n_mfcc koefisien
        from scipy.fftpack import dct
        mfcc = dct(filter_banks, type=2, axis=1, norm="ortho")[:, :n_mfcc]

        # Normalisasi per frame
        mfcc -= np.mean(mfcc, axis=0)
        std   = np.std(mfcc, axis=0)
        mfcc /= (std + 1e-10)

        return mfcc  # shape: (n_frames, n_mfcc)

    @staticmethod
    def _hz_to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    @staticmethod
    def _mel_to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    # ── DTW Distance ──────────────────────────────────────────────────────────
    def _dtw_distance(self, seq1: np.ndarray, seq2: np.ndarray) -> float:
        """
        Hitung jarak DTW antara dua sekuens MFCC.
        Kompleksitas: O(n*m) waktu dan memori.
        """
        n, m = len(seq1), len(seq2)
        dtw = np.full((n + 1, m + 1), np.inf)
        dtw[0, 0] = 0.0

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = np.linalg.norm(seq1[i-1] - seq2[j-1])
                dtw[i, j] = cost + min(dtw[i-1, j],
                                       dtw[i, j-1],
                                       dtw[i-1, j-1])
        return dtw[n, m] / (n + m)

    # ── Load Dataset Templates ─────────────────────────────────────────────────
    def _load_templates(self):
        """Muat seluruh file .wav dari dataset dan ekstrak MFCC-nya."""
        loaded = 0
        for wav_path in self.dataset_dir.rglob("*.wav"):
            token = wav_path.stem.lower()
            with wave.open(str(wav_path), "rb") as wf:
                audio = wf.readframes(wf.getnframes())
            self.templates[token] = self._extract_mfcc(audio)
            loaded += 1
        print(f"  [STT] Loaded {loaded} template(s) dari dataset.")

    # ── Pengenalan Utama ──────────────────────────────────────────────────────
    def recognize(self, audio_bytes: bytes) -> str:
        """
        Cocokkan audio input dengan template.
        Return token dengan DTW distance terkecil.
        """
        if not self.templates:
            return "[dataset kosong – rekam dulu]"

        input_mfcc = self._extract_mfcc(audio_bytes)
        best_token = None
        best_dist  = float("inf")

        for token, tmpl_mfcc in self.templates.items():
            d = self._dtw_distance(input_mfcc, tmpl_mfcc)
            if d < best_dist:
                best_dist  = d
                best_token = token

        confidence = max(0, 100 - int(best_dist * 10))
        print(f"  [STT] → '{best_token}' (confidence ≈ {confidence}%, dist={best_dist:.3f})")
        return best_token or "[tidak dikenali]"

    def recognize_sentence(self, audio_chunks: list[bytes]) -> str:
        """Kenali serangkaian chunk audio, satukan jadi kalimat."""
        words = [self.recognize(chunk) for chunk in audio_chunks]
        return " ".join(words)


# ═════════════════════════════════════════════════════════════════════════════
#  BAGIAN 3 – TEXT TO SPEECH (TTS)
# ═════════════════════════════════════════════════════════════════════════════

class TextToSpeech:
    """
    Text-To-Speech berbasis konkatenasi audio.

    Cara kerja:
      1. Parse teks menjadi daftar token
      2. Cari file .wav yang sesuai di dataset
      3. Gabungkan semua file .wav secara berurutan
      4. Putar / simpan hasilnya
    """

    def __init__(self, dataset_dir: Path):
        self.dataset_dir = dataset_dir
        self.audio_map   = self._build_audio_map()
        self.pa          = pyaudio.PyAudio()

    def _build_audio_map(self) -> dict[str, Path]:
        """Buat peta token → path file .wav."""
        audio_map = {}
        for wav_path in self.dataset_dir.rglob("*.wav"):
            audio_map[wav_path.stem.lower()] = wav_path
        # Tambahkan alias: simbol → nama panjangnya
        for sym, name in SYMBOLS.items():
            if name in audio_map and sym not in audio_map:
                audio_map[sym] = audio_map[name]
        print(f"  [TTS] Audio map: {len(audio_map)} entri.")
        return audio_map

    def _tokenize(self, text: str) -> list[str]:
        """
        Pecah teks menjadi token yang dikenali.
        Contoh: "1+1=2" → ["1", "+", "1", "=", "2"]
        """
        tokens = []
        i = 0
        text = text.lower().strip()
        while i < len(text):
            ch = text[i]
            if ch == " ":
                i += 1
                continue
            # Coba dua karakter dulu (misal "10")
            if i + 1 < len(text) and text[i:i+2] in self.audio_map:
                tokens.append(text[i:i+2])
                i += 2
            elif ch in self.audio_map:
                tokens.append(ch)
                i += 1
            else:
                # Coba cocokkan kata panjang (min 2 huruf)
                matched = False
                for length in range(min(10, len(text) - i), 1, -1):
                    word = text[i:i+length]
                    if word in self.audio_map:
                        tokens.append(word)
                        i += length
                        matched = True
                        break
                if not matched:
                    print(f"  [TTS] ⚠ Token '{ch}' tidak ditemukan, dilewati.")
                    i += 1
        return tokens

    def _load_wav_data(self, path: Path) -> tuple[bytes, int, int]:
        """Baca raw PCM dari file .wav, kembalikan (data, sample_rate, sampwidth)."""
        with wave.open(str(path), "rb") as wf:
            sr  = wf.getframerate()
            sw  = wf.getsampwidth()
            ch  = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        # Konversi ke mono jika stereo
        if ch == 2:
            samples = np.frombuffer(raw, dtype=np.int16)
            mono    = ((samples[0::2].astype(np.int32) +
                        samples[1::2].astype(np.int32)) // 2).astype(np.int16)
            raw = mono.tobytes()
        # Resample sederhana jika sample rate berbeda
        if sr != SAMPLE_RATE:
            ratio   = SAMPLE_RATE / sr
            samples = np.frombuffer(raw, dtype=np.int16)
            n_new   = int(len(samples) * ratio)
            resampled = np.interp(
                np.linspace(0, len(samples)-1, n_new),
                np.arange(len(samples)),
                samples
            ).astype(np.int16)
            raw = resampled.tobytes()
        return raw, SAMPLE_RATE, sw

    def _add_silence(self, ms: int = 120) -> bytes:
        """Buat buffer hening sepanjang `ms` milidetik."""
        n_samples = int(SAMPLE_RATE * ms / 1000)
        return (b"\x00\x00" * n_samples)

    def synthesize(self, text: str) -> bytes:
        """
        Ubah teks ke audio (bytes PCM) dengan konkatenasi file wav.
        """
        tokens = self._tokenize(text)
        if not tokens:
            print("  [TTS] Tidak ada token yang dikenali.")
            return b""

        print(f"  [TTS] Token: {tokens}")
        pcm_parts = []

        for token in tokens:
            if token in self.audio_map:
                raw, _, _ = self._load_wav_data(self.audio_map[token])
                pcm_parts.append(raw)
                pcm_parts.append(self._add_silence(100))
            else:
                print(f"  [TTS] ⚠ '{token}' tidak ada di audio_map")

        return b"".join(pcm_parts)

    def play(self, pcm_data: bytes):
        """Putar PCM data langsung ke speaker."""
        if not pcm_data:
            print("  [TTS] Tidak ada audio untuk diputar.")
            return
        stream = self.pa.open(
            format   = FORMAT,
            channels = CHANNELS,
            rate     = SAMPLE_RATE,
            output   = True
        )
        stream.write(pcm_data)
        stream.stop_stream()
        stream.close()
        print("  [TTS] ▶ Audio selesai diputar.")

    def save(self, pcm_data: bytes, path: Path):
        """Simpan PCM data ke file .wav."""
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(self.pa.get_sample_size(FORMAT))
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm_data)
        print(f"  [TTS] 💾 Disimpan ke: {path}")

    def speak(self, text: str, save_path: Path = None):
        """Synthesize, putar, dan opsional simpan."""
        print(f"\n  [TTS] Memproses: \"{text}\"")
        pcm = self.synthesize(text)
        self.play(pcm)
        if save_path:
            self.save(pcm, save_path)

    def close(self):
        self.pa.terminate()


# ═════════════════════════════════════════════════════════════════════════════
#  BAGIAN 4 – MANAJEMEN DATASET (Rekam / Cek Status)
# ═════════════════════════════════════════════════════════════════════════════

class DatasetManager:
    """
    Utilitas untuk merekam dan mengelola dataset suara sendiri.
    Setiap token direkam sebagai: dataset/alphabet/a.wav, numbers/0.wav, dst.
    """

    TOKEN_MAP = {
        "alphabet": {t: ALPHA_DIR / f"{t}.wav" for t in ALPHABET},
        "numbers" : {t: NUM_DIR  / f"{t}.wav" for t in NUMBERS},
        "symbols" : {n: SYM_DIR  / f"{n}.wav" for n in SYMBOLS.values()},
    }

    def __init__(self):
        self.recorder = AudioRecorder()

    def status(self) -> dict:
        """Cek berapa token yang sudah direkam vs yang diperlukan."""
        result = {}
        for group, tokens in self.TOKEN_MAP.items():
            recorded = [t for t, p in tokens.items() if p.exists()]
            missing  = [t for t, p in tokens.items() if not p.exists()]
            result[group] = {
                "total"   : len(tokens),
                "recorded": len(recorded),
                "missing" : missing
            }
        return result

    def print_status(self):
        status = self.status()
        total_rec = sum(v["recorded"] for v in status.values())
        total_all = sum(v["total"]    for v in status.values())
        print(f"\n{'='*55}")
        print(f"  STATUS DATASET ({total_rec}/{total_all} token direkam)")
        print(f"{'='*55}")
        for group, info in status.items():
            icon = "✅" if info["missing"] == [] else "⚠️ "
            print(f"  {icon} {group.upper():10} : {info['recorded']}/{info['total']} rekaman")
            if info["missing"]:
                preview = info["missing"][:8]
                suffix  = f" ... (+{len(info['missing'])-8} lagi)" if len(info['missing']) > 8 else ""
                print(f"             Belum: {preview}{suffix}")
        print(f"{'='*55}\n")

    def record_token(self, group: str, token: str):
        """Rekam satu token (dengan konfirmasi user)."""
        path = self.TOKEN_MAP[group][token]
        display = f"{group}/{token}"
        input(f"  Siap rekam [{display}] – tekan ENTER lalu ucapkan '{token}'...")
        self.recorder.record(RECORD_SEC, path)

    def record_all_missing(self):
        """Rekam semua token yang belum ada."""
        for group, tokens in self.TOKEN_MAP.items():
            for token, path in tokens.items():
                if not path.exists():
                    self.record_token(group, token)

    def record_group(self, group: str):
        """Rekam semua token dalam satu grup (hanya yang belum ada)."""
        tokens = self.TOKEN_MAP[group]
        missing = {t: p for t, p in tokens.items() if not p.exists()}
        if not missing:
            print(f"  Semua token '{group}' sudah terekam ✓")
            return
        print(f"\n  Akan merekam {len(missing)} token untuk '{group}':")
        for token, path in missing.items():
            self.record_token(group, token)

    def close(self):
        self.recorder.close()


# ═════════════════════════════════════════════════════════════════════════════
#  BAGIAN 5 – MENU UTAMA (CLI Interface)
# ═════════════════════════════════════════════════════════════════════════════

def print_header():
    print("""
╔══════════════════════════════════════════════════════════╗
║        APLIKASI SPEECH TO TEXT & TEXT TO SPEECH          ║
║   IFB-306 Pengenalan Ucapan – ITENAS Bandung 2025/2026   ║
╠══════════════════════════════════════════════════════════╣
║  Dataset: Alfabet (a-z) | Bilangan (0-10) | Simbol       ║
╚══════════════════════════════════════════════════════════╝
""")

def menu_dataset(dm: DatasetManager):
    while True:
        print("""
  [MENU DATASET]
  1. Lihat status dataset
  2. Rekam semua huruf alfabet (a-z)
  3. Rekam semua bilangan (0-10)
  4. Rekam semua simbol aritmatika (+,-,*,:)
  5. Rekam semua token yang belum ada
  0. Kembali
""")
        pilihan = input("  Pilih: ").strip()
        if   pilihan == "1": dm.print_status()
        elif pilihan == "2": dm.record_group("alphabet")
        elif pilihan == "3": dm.record_group("numbers")
        elif pilihan == "4": dm.record_group("symbols")
        elif pilihan == "5": dm.record_all_missing()
        elif pilihan == "0": break
        else: print("  Pilihan tidak valid.")

def menu_stt(stt: SpeechToText, recorder: AudioRecorder):
    print("""
  [MENU SPEECH TO TEXT]
  Bicara ke mikrofon → sistem akan mengenali token.
  Tekan Ctrl+C untuk berhenti.
""")
    try:
        while True:
            audio = recorder.listen_once(max_seconds=5.0)
            result = stt.recognize(audio)
            print(f"  ► Dikenali: {result}\n")
    except KeyboardInterrupt:
        print("\n  [STT] Dihentikan.")

def menu_tts(tts: TextToSpeech):
    while True:
        print("""
  [MENU TEXT TO SPEECH]
  1. Ucapkan teks output soal: "1+1=2 1+2=3 3+1=4 123 sayang semuanya"
  2. Masukkan teks custom
  3. Simpan output soal ke file .wav
  0. Kembali
""")
        pilihan = input("  Pilih: ").strip()
        if pilihan == "1":
            tts.speak(TARGET_TEXT)
        elif pilihan == "2":
            teks = input("  Masukkan teks: ")
            tts.speak(teks)
        elif pilihan == "3":
            out = OUTPUT_DIR / "output_soal.wav"
            tts.speak(TARGET_TEXT, save_path=out)
        elif pilihan == "0":
            break
        else:
            print("  Pilihan tidak valid.")

def main():
    try:
        check_and_install("scipy")
    except Exception:
        pass

    print_header()

    # Inisialisasi komponen
    dm       = DatasetManager()
    recorder = AudioRecorder()
    stt      = SpeechToText(DATASET_DIR)
    tts      = TextToSpeech(DATASET_DIR)

    dm.print_status()

    try:
        while True:
            print("""
  [MENU UTAMA]
  1. Manajemen Dataset (rekam suara sendiri)
  2. Speech To Text  (kenali ucapan dari mikrofon)
  3. Text To Speech  (hasilkan suara dari teks)
  4. Demo: Output Soal  → ucapkan target kalimat
  0. Keluar
""")
            pilihan = input("  Pilih: ").strip()
            if   pilihan == "1": menu_dataset(dm)
            elif pilihan == "2": menu_stt(stt, recorder)
            elif pilihan == "3": menu_tts(tts)
            elif pilihan == "4":
                print(f'\n  Output soal: "{TARGET_TEXT}"')
                tts.speak(TARGET_TEXT,
                          save_path=OUTPUT_DIR / "output_soal.wav")
            elif pilihan == "0":
                print("  Sampai jumpa!")
                break
            else:
                print("  Pilihan tidak valid.")
    finally:
        dm.close()
        recorder.close()
        tts.close()


if __name__ == "__main__":
    main()
