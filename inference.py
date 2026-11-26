# inference.py - Detection, prediction, fusion
import numpy as np
from calibration import extract_vocal_features, normalize_features, stress_score_from_zscores
import cv2
import torch
import librosa
import numpy as np
import sounddevice as sd
import queue
import time
import threading
from speech import run_stt_worker
from audio_stream import AudioHub
from baselines import GENERIC_VOCAL_BASELINE
from fusion import fuse_signals  # noqa: F401  (re-exported for app.py)
from torchvision import transforms

FACE_EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
AUDIO_EMOTIONS = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']
SAMPLE_RATE = 22050
AUDIO_DURATION = 3

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

face_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

def detect_face_emotion(frame, face_model):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return None, None, frame
    x, y, bw, bh = faces[0]
    face = frame[y:y+bh, x:x+bw]
    if face.size == 0:
        return None, None, frame
    tensor = face_transform(face).unsqueeze(0)
    with torch.no_grad():
        output = face_model(tensor)
        probs = torch.softmax(output, dim=1)
        idx = probs.argmax().item()
        confidence = probs.max().item()
    emotion = FACE_EMOTIONS[idx]
    cv2.rectangle(frame, (x, y), (x+bw, y+bh), (30, 30, 30), 2)
    cv2.putText(frame, f"{emotion} {confidence:.0%}",
                (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
    return emotion, confidence, frame

audio_result_queue = queue.Queue()
vocal_stress_queue = queue.Queue()
transcript_queue = queue.Queue()
generic_vocal_queue = queue.Queue()

SILENCE_ENERGY = 0.0005   # clips quieter than this are treated as silence

_vocal_baseline = {"value": None}
_audio_state = {"running": False}
_audio_lock = threading.Lock()


def set_vocal_baseline(baseline):
    """Call after every calibration so the audio thread judges the CURRENT person."""
    _vocal_baseline["value"] = baseline


def _process_clip(audio, audio_model):
    """Classify one 3-second clip and push the results to the queues."""
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40)
    max_len = 130
    if mfcc.shape[1] < max_len:
        mfcc = np.pad(mfcc, ((0, 0), (0, max_len - mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :max_len]
    tensor = torch.FloatTensor(mfcc).unsqueeze(0)
    with torch.no_grad():
        output = audio_model(tensor)
        idx = output.argmax().item()
    audio_result_queue.put(AUDIO_EMOTIONS[idx])

    # Vocal stress: only when someone is actually speaking
    vocal_baseline = _vocal_baseline["value"]
    if vocal_baseline is None:
        return
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < SILENCE_ENERGY:
        return
    raw = extract_vocal_features(audio, sr=SAMPLE_RATE)
    if raw["pitch_mean"] == 0.0:      # no voiced sound found
        return
    vs = stress_score_from_zscores(normalize_features(raw, vocal_baseline))
    if not (np.isnan(vs) or np.isinf(vs)):
        vocal_stress_queue.put(vs)
    # the same reading judged against a generic (not personal) baseline
    gs = stress_score_from_zscores(normalize_features(raw, GENERIC_VOCAL_BASELINE))
    if not (np.isnan(gs) or np.isinf(gs)):
        generic_vocal_queue.put(gs)


def record_and_predict(audio_model, vocal_baseline=None):
    """Runs forever in a background thread.

    One microphone stream feeds two jobs:
      1. this loop: every 3 seconds -> voice emotion + vocal stress
      2. a live speech-to-text thread: full sentences as they are spoken
    A bad clip never stops the loop.
    """
    set_vocal_baseline(vocal_baseline)
    with _audio_lock:
        if _audio_state["running"]:
            return                    # already running: only the baseline was updated
        _audio_state["running"] = True
    try:
        hub = AudioHub(SAMPLE_RATE).start()
    except Exception as e:
        print(f"Microphone could not be opened: {e}")
        _audio_state["running"] = False
        return
    threading.Thread(target=run_stt_worker, args=(hub.stt_queue, transcript_queue, SAMPLE_RATE),
                     daemon=True).start()

    needed = int(AUDIO_DURATION * SAMPLE_RATE)
    pieces, count = [], 0
    while True:
        try:
            chunk = hub.emotion_queue.get(timeout=1.0)
        except queue.Empty:
            continue
        pieces.append(chunk)
        count += len(chunk)
        if count < needed:
            continue
        audio = np.concatenate(pieces)[:needed]
        pieces, count = [], 0
        try:
            audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
            audio = np.clip(audio, -1.0, 1.0)
            _process_clip(audio, audio_model)
        except Exception as e:
            print(f"Audio clip skipped: {e}")

EMOTION_MAP = {
    'angry': 'Angry', 'disgust': 'Disgust', 'fear': 'Fearful',
    'happy': 'Happy', 'neutral': 'Neutral', 'sad': 'Sad', 'surprise': 'Surprised',
}

def fuse_emotions(face_emotion, audio_emotion):
    if face_emotion is None and audio_emotion is None:
        return "Awaiting signal", False
    if face_emotion is None:
        return audio_emotion, False
    if audio_emotion is None:
        return face_emotion, False
    face_mapped = EMOTION_MAP.get(face_emotion.lower(), face_emotion)
    if face_mapped.lower() == audio_emotion.lower():
        return face_mapped, True
    return f"{face_emotion} / {audio_emotion}", False