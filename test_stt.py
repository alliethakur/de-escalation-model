"""Standalone speech-to-text test. Does NOT touch the app.
Records 3 seconds, transcribes with faster-whisper, prints text + time taken."""
import time
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000   # Whisper expects 16 kHz
SECONDS = 3
MODEL_SIZE = "tiny"   # try "base" if tiny is too inaccurate

t0 = time.time()
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
print(f"Model loaded in {time.time() - t0:.1f}s")

for i in range(3):
    input(f"\nRound {i + 1}/3 - press Enter, then speak for {SECONDS}s...")
    audio = sd.rec(int(SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    audio = np.nan_to_num(audio.flatten())

    t1 = time.time()
    segments, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=True)
    text = " ".join(s.text.strip() for s in segments)
    print(f"Text: {text or '(nothing heard)'}")
    print(f"Transcribe time: {time.time() - t1:.2f}s")
