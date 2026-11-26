# De-Escalation Model

Real-time face, voice and speech stress analysis with **per-person calibration**, built as a training aid for police de-escalation practice.

Instead of judging everyone against one "average" face and voice, the system learns what each person looks and sounds like when calm, then measures how far they move from *their own* baseline.

**Team:** Allie Thakur, Kenesha Watt Q, Syed Anshu, Dileep M N
**Guide:** Ms. Sandhya Kumari, Dept. of AI & ML, CMR Institute of Technology

## How it works

1. **Calibrate** (about 20 s): stay neutral for 5 s, then read one sentence aloud.
2. **Live analysis:** face emotion (EfficientNet-B0), voice emotion (BiLSTM on MFCC), and a live transcript (faster-whisper `tiny`) checked against keyword lists.
3. **Three-signal vote:** face, voice tone and words each give a state; the majority wins, and personal stress breaks ties.
4. **Personal stress score:** z-scores against your own baseline, compared with a generic baseline.
5. **Logging and report:** readings go to a local SQLite file, and the Session Report page shows the timeline and comparison.

## Setup (Windows, Python 3.11)

```powershell
git clone https://github.com/alliethakur/de-escalation-model.git
cd de-escalation-model
py -3.11 -m venv venv
venv\Scripts\Activate.ps1
pip install torch==2.5.1 torchvision==0.20.1 --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`mediapipe` must be 0.10.14. Keep `face_model.pth` and `audio_model.pth` in the project folder. A webcam and microphone are needed, and internet on the first run (the speech model downloads once).

## Run

```powershell
streamlit run app.py
```

Open http://localhost:8501. After a session, open http://localhost:8501/Session_Report.

## Tests

```powershell
python -m unittest tests.test_core -v
```

## Files

| File | Job |
|---|---|
| `app.py` | Live page and calibration flow |
| `pages/Session_Report.py` | Report page |
| `inference.py`, `models.py` | Models, face detection, audio thread |
| `speech.py`, `segmenter.py`, `audio_stream.py` | Speech to text and sentence cutting |
| `fusion.py` | Three-signal vote |
| `calibration.py`, `baselines.py` | Baselines and stress score |
| `storage.py` | SQLite logging |
| `tests/test_core.py` | 23 unit tests |

## Limits

- Models were trained on acted datasets (FER-2013, RAVDESS), so real-world accuracy is lower.
- Word analysis is keyword matching, and the `tiny` speech model can mishear accents and noise.
- This is a training aid, not a tool for judging real people.
