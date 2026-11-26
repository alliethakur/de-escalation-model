# speech.py - Speech-to-text and simple text analysis
import queue
import threading
import numpy as np
import librosa

WHISPER_RATE = 16000
MIN_ENERGY = 0.0003         # below this the clip is treated as silence
_model = None
_lock = threading.Lock()

# Small word lists (plain keyword matching, no extra ML model)
AGGRESSIVE = {"kill", "shoot", "gun", "knife", "fight", "hit", "punch", "hurt", "die",
              "shut", "stupid", "idiot", "damn", "hell", "back off", "get out", "fuck", "shit"}
COMMAND = {"step back", "stay back", "hands up", "get down", "right now", "drop it",
           "move", "now", "back"}
DISTRESS = {"help", "scared", "afraid", "please", "stop", "can't", "cannot", "panic",
            "hurting", "crying", "sorry", "don't", "no"}
CALM = {"okay", "ok", "understand", "listen", "calm", "relax", "thank", "thanks",
        "fine", "sure", "alright", "talk"}


def _get_model():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel("tiny", device="cpu", compute_type="int8")
    return _model


def transcribe(audio, sample_rate):
    """Return the spoken text for a mono float audio clip ('' if silent)."""
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < MIN_ENERGY:
        return ""
    clip = librosa.resample(audio, orig_sr=sample_rate, target_sr=WHISPER_RATE)
    segments, _ = _get_model().transcribe(clip, language="en", beam_size=1, vad_filter=True,
                                          condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segments).strip()


def analyze_text(text):
    """Return (label, matched_words) using the keyword lists."""
    lowered = text.lower()
    words = {w.strip(".,!?\"'") for w in lowered.split()}
    aggressive = sorted(w for w in AGGRESSIVE if (w in words or (" " in w and w in lowered)))
    command = sorted(w for w in COMMAND if (w in words or (" " in w and w in lowered)))
    distress = sorted(w for w in DISTRESS if w in words)
    calm = sorted(w for w in CALM if w in words)
    if aggressive:
        return "Aggressive words", aggressive
    if command:
        return "Commanding words", command
    if distress and len(distress) >= len(calm):
        return "Distress words", distress
    if calm:
        return "Calm words", calm
    return "Neutral", []


def run_stt_worker(stt_queue, out_queue, sample_rate):
    """Live transcript. Runs forever in a background thread.

    Reads 0.1 s audio blocks, finds sentences, and puts one of these on out_queue:
      ("partial", text, label, words)  sentence still being spoken
      ("final",   text, label, words)  sentence finished
      ("clear",   "",   "",    [])     nothing usable was heard
    """
    from segmenter import UtteranceSegmenter
    segmenter = UtteranceSegmenter(sample_rate)
    while True:
        try:
            block = stt_queue.get(timeout=1.0)
        except queue.Empty:
            continue
        try:
            for kind, audio in segmenter.feed(block):
                if kind == "clear":
                    out_queue.put(("clear", "", "", []))
                    continue
                if kind == "partial" and stt_queue.qsize() > 5:
                    continue                      # falling behind: skip live updates
                text = transcribe(audio, sample_rate)
                if not text:
                    if kind == "final":
                        out_queue.put(("clear", "", "", []))
                    continue
                label, matched = analyze_text(text)
                if kind == "final":
                    print(f"[stt] {text!r} -> {label}")
                out_queue.put((kind, text, label, matched))
        except Exception as e:
            print(f"Speech-to-text skipped: {e}")
