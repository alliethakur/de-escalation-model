# De-Escalation Model (Emotive Phase 2)

Real-time face + voice + speech analysis with **per-person calibration**, built as a training tool for police de-escalation practice.

Instead of judging everyone against one "average" face and voice, the system first learns what each person looks and sounds like when calm, then measures how far they move from *their own* baseline.

**Team:** Allie Thakur, Kenesha Watt Q, Syed Anshu, Dileep M N
**Guide:** Ms. Sandhya Kumari, Dept. of AI & ML, CMR Institute of Technology

---

## What it does

1. **Calibration (about 20 seconds):** stay neutral for 5 s (face), then read one sentence aloud (voice).
2. **Live analysis:** every webcam frame and every 3 s of audio is analysed.
   - Face emotion: EfficientNet-B0 (trained on FER-2013)
   - Voice emotion: BiLSTM on MFCC features (trained on RAVDESS)
   - Spoken words: a **live transcript** (faster-whisper `tiny`) that follows full sentences as you speak, then a keyword check (aggressive, commanding, distress, calm words)
3. **Three-signal vote:** face, voice tone and words each give a state (Calm, Tense or Distressed). The majority wins, e.g. "Calm - 2 of 3 agree (voice differs)". If all differ, the personal stress level breaks the tie.
4. **Personal stress score:** facial geometry (MediaPipe) and vocal pitch/energy (librosa) are compared with your own baseline using z-scores (how many standard deviations away from your normal).
5. **Generic vs personal comparison:** each reading is also scored against a generic baseline, so we can show how often a one-size-fits-all system would raise false alarms.
6. **Logging:** readings are saved to a local SQLite file (`sessions.db`) about twice a second.
7. **Session Report page:** stress timeline, personal vs generic comparison, emotion counts and what was said.

## Screenshots

**Live page** (face covered for privacy). Here the face reads Happy, the voice tone reads Fearful and the words are Neutral, so the signals differ and the high personal stress decides the state.

![Live page](docs/screenshots/live_page.png)

**Session Report page**, with the stress timeline and the personal vs generic comparison.

![Session Report](docs/screenshots/session_report.png)

## Project structure

| File | Job |
|---|---|
| `app.py` | Streamlit live page: layout, calibration flow, live loop |
| `pages/Session_Report.py` | Report page that reads `sessions.db` (open `localhost:8501/Session_Report`, or the sidebar `>` arrow) |
| `models.py` | Model definitions and loading (`face_model.pth`, `audio_model.pth`) |
| `inference.py` | Face detection, face/voice prediction, background audio thread |
| `speech.py` | Speech-to-text and keyword analysis |
| `segmenter.py` | Cuts the microphone stream into spoken sentences |
| `audio_stream.py` | One shared microphone stream for emotion and speech |
| `fusion.py` | Three-signal vote |
| `calibration.py` | Baselines, feature extraction, z-score normalization, stress score |
| `baselines.py` | Generic reference baselines used for the comparison |
| `storage.py` | SQLite logging |
| `styles.py` | CSS for the interface |
| `tests/test_core.py` | Unit tests |
| `test_stt.py` | Stand-alone microphone and speech-to-text check |
| `docs/screenshots/` | Images used in this README |
| `.streamlit/config.toml` | Light theme so the pages are readable in browser dark mode |
| `requirements.txt` | Python packages |

## Requirements

- Windows 10/11
- **Python 3.11** (3.12+ breaks some packages)
- A webcam and a microphone
- Internet on the first run (the speech model downloads once, about 75 MB)
- About 3 GB free disk space

## Setup

```powershell
git clone https://github.com/alliethakur/phase2-emotion-v2.git
cd phase2-emotion-v2

py -3.11 -m venv venv
venv\Scripts\Activate.ps1

# 1. PyTorch (CPU) first
pip install torch==2.5.1 torchvision==0.20.1 --extra-index-url https://download.pytorch.org/whl/cpu

# 2. Everything else
pip install -r requirements.txt
```

`mediapipe` must be **0.10.14**. Newer versions removed `mp.solutions` and the app crashes.
Keep `face_model.pth` and `audio_model.pth` in the project folder.

## Run

```powershell
streamlit run app.py
```

Open http://localhost:8501 and allow camera and microphone access.

## How to use

1. Stay neutral with your face in view for 5 seconds.
2. Read the sentence on screen aloud, then stop. Recording ends after about 2 seconds of silence.
3. The live feed starts. The Face and Voice cards are in the middle and the Fused card (final state, stress gauge, 20 second stress history) is on the right. The Voice card shows a live transcript of everything you say, with a coloured word-analysis label.
4. Click **Stop session** to end. Click **Start session** to calibrate again (for a new person).
5. After stopping, open **http://localhost:8501/Session_Report** (or the sidebar `>` at the top left) to review the session.

## Run the tests

```powershell
python -m unittest tests.test_core -v
```

There are 23 tests (vote logic, stress maths, sentence cutting, text labels and database logging). All should pass.

## Saved data

`sessions.db` is created automatically.

- **sessions:** session id, start time, face baseline, vocal baseline
- **readings:** timestamp, face stress, vocal stress, combined stress, face emotion, voice emotion, transcript, word analysis, generic face stress, generic vocal stress

Open it with the VS Code "SQLite Viewer" extension or `sqlite3 sessions.db`. Older databases are upgraded automatically.

## Results (Phase 1 models)

| Model | Dataset | Accuracy |
|---|---|---|
| EfficientNet-B0 (face) | FER-2013 | 65.81% |
| BiLSTM (voice) | RAVDESS | 59.03% |

Speed: about 12-13 FPS on CPU (measured, before speech-to-text was added).

## Why it runs locally

The app reads the camera and microphone of the computer it runs on, so it cannot run on a cloud web host. It also keeps all video, audio and data on the user's own machine, which suits a training tool.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot access webcam` | Close other apps using the camera. End leftover `python.exe` processes and restart. |
| `module 'mediapipe' has no attribute 'solutions'` | `pip install mediapipe==0.10.14` |
| Face stress stays at 0 | Keep your face in view. If no face was found during calibration, click Stop then Start. |
| Voice card says "Listening..." and no words appear | Speak clearly for a few seconds. The terminal prints `[stt]` lines showing what was heard. |
| Speech model will not download | Check your internet on the first run. |
| Packages fail on Python 3.12+ | Recreate the venv with `py -3.11 -m venv venv`. |
| `use_container_width` warnings | Harmless Streamlit notice. |

## Known limitations

- Voice and face emotion models were trained on acted or posed datasets, so accuracy on real emotion is lower.
- The word analysis is simple keyword matching, not a trained model. Speech-to-text (`tiny`) can mishear accents and noisy rooms.
- Stress uses absolute z-scores, so it shows how far from normal, not the direction.
- The generic baseline is built from our own recorded sessions (face) and typical adult speech values (voice), not from a large population study.
- This is a **training aid**, not a tool for judging real people.

## Future work

- More datasets (RAF-DB, CREMA-D, SAVEE, MELD) and cross-dataset tests
- Feature-level fusion
- A trained text-emotion model in place of keyword lists
- A user study with 10-15 people comparing generic and personal baselines
