"""
generate_dummy_dataset.py
─────────────────────────
Buat file .wav placeholder untuk setiap token dataset menggunakan
sinyal sine yang diberi frekuensi unik per token.

Dipakai SEMENTARA sebelum Anda merekam suara sendiri.
Jalankan: python generate_dummy_dataset.py
"""

import wave
import struct
import math
import os
from pathlib import Path

# ─── Path dataset ─────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
ALPHA_DIR  = BASE_DIR / "audio_dataset" / "alphabet"
NUM_DIR    = BASE_DIR / "audio_dataset" / "numbers"
SYM_DIR    = BASE_DIR / "audio_dataset" / "symbols"

for d in [ALPHA_DIR, NUM_DIR, SYM_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
DURATION    = 0.5   # detik per token
AMPLITUDE   = 16000


def make_sine_wav(path: Path, freq: float, duration: float = DURATION):
    """Buat file .wav berisi gelombang sine pada frekuensi `freq` Hz."""
    if path.exists():
        return  # jangan overwrite rekaman asli
    n_samples = int(SAMPLE_RATE * duration)
    samples   = [
        int(AMPLITUDE * math.sin(2 * math.pi * freq * t / SAMPLE_RATE))
        for t in range(n_samples)
    ]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))
    print(f"  ✓ {path.relative_to(BASE_DIR)}")


def main():
    print("=== Generate Dummy Dataset (Sine Wave Placeholder) ===\n")

    # ── Alfabet a-z (frekuensi 200–1100 Hz, langkah 35 Hz) ──────────────────
    print("[1] Alfabet (a-z):")
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    for i, ch in enumerate(alphabet):
        freq = 200 + i * 35          # 200, 235, 270, ... 1075 Hz
        make_sine_wav(ALPHA_DIR / f"{ch}.wav", freq)

    # ── Bilangan 0-10 (frekuensi 1200–1700 Hz, langkah 50 Hz) ───────────────
    print("\n[2] Bilangan (0-10):")
    for n in range(11):
        freq = 1200 + n * 50         # 1200, 1250, ... 1700 Hz
        make_sine_wav(NUM_DIR / f"{n}.wav", freq)

    # ── Simbol aritmatika ─────────────────────────────────────────────────────
    print("\n[3] Simbol aritmatika:")
    symbols = {
        "tambah"      : 1800,
        "kurang"      : 1900,
        "kali"        : 2000,
        "bagi"        : 2100,
        "sama dengan" : 2200,
    }
    for name, freq in symbols.items():
        safe_name = name.replace(" ", "_")
        make_sine_wav(SYM_DIR / f"{safe_name}.wav", freq)
        # Juga simpan dengan nama tanpa underscore
        make_sine_wav(SYM_DIR / f"{name}.wav", freq)

    print("\n✅ Dummy dataset selesai dibuat.")
    print("   Ganti file-file ini dengan rekaman suara ASLI Anda!")
    print(f"   Lokasi: {BASE_DIR / 'audio_dataset'}\n")


if __name__ == "__main__":
    main()
