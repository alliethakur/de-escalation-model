# baselines.py - Generic ("one size fits all") reference baselines
#
# These represent a typical person. They are used ONLY to show what happens
# WITHOUT per-person calibration, so we can compare generic vs personal stress.
#
# Face: mean and spread (std) of the calibration baselines recorded in our own
#       sessions (18 sessions, across people). Spread = difference between people.
# Voice: typical adult speaking values (pitch about 165 Hz averaged over male
#        and female voices; microphone energy for normal speech).

GENERIC_FACE_BASELINE = {
    "left_ear":       {"mean": 0.2445,  "std": 0.0281},
    "right_ear":      {"mean": 0.2604,  "std": 0.0321},
    "mouth_openness": {"mean": 0.4018,  "std": 0.0332},
    "brow_position":  {"mean": 35.6438, "std": 3.4717},
}

GENERIC_VOCAL_BASELINE = {
    "pitch_mean":  {"mean": 165.0,  "std": 45.0},
    "pitch_std":   {"mean": 25.0,   "std": 10.0},
    "energy_mean": {"mean": 0.005,  "std": 0.003},
    "energy_std":  {"mean": 0.0035, "std": 0.002},
}

# A stress score at or above this counts as "elevated"
ELEVATED_THRESHOLD = 1.8
