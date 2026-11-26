"""Unit tests. Run from the project folder:  python -m unittest discover tests -v"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baselines import GENERIC_FACE_BASELINE, GENERIC_VOCAL_BASELINE
from fusion import fuse_signals
from speech import analyze_text
from segmenter import UtteranceSegmenter
import numpy as np
import storage


class TestFusion(unittest.TestCase):
    def test_all_agree(self):
        state, detail, agree = fuse_signals("Happy", "Calm", "Calm words", 0.2)
        self.assertEqual(state, "Calm")
        self.assertTrue(agree)

    def test_majority_wins_over_one_outlier(self):
        state, detail, agree = fuse_signals("Happy", "Fearful", "Calm words", 0.5)
        self.assertEqual(state, "Calm")
        self.assertFalse(agree)
        self.assertIn("voice", detail)

    def test_tie_high_stress_picks_tense(self):
        state, _, _ = fuse_signals("Angry", "Happy", None, 2.5)
        self.assertEqual(state, "Tense")

    def test_tie_low_stress_picks_calm(self):
        state, _, _ = fuse_signals("Angry", "Happy", None, 0.3)
        self.assertEqual(state, "Calm")

    def test_tie_medium_stress_is_mixed(self):
        state, _, _ = fuse_signals("Angry", "Happy", None, 1.2)
        self.assertEqual(state, "Mixed signals")

    def test_no_signals(self):
        self.assertEqual(fuse_signals(None, None, None, 0.0)[0], "Awaiting signal")

    def test_single_signal(self):
        state, detail, agree = fuse_signals("Sad", None, None, 0.0)
        self.assertEqual(state, "Distressed")
        self.assertFalse(agree)

    def test_surprise_abstains(self):
        self.assertEqual(fuse_signals("Surprise", "Surprised", None, 0.0)[0], "Awaiting signal")


class TestTextAnalysis(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(analyze_text("I will hurt you")[0], "Aggressive words")
        self.assertEqual(analyze_text("Step back right now")[0], "Commanding words")
        self.assertEqual(analyze_text("Please stop I am scared")[0], "Distress words")
        self.assertEqual(analyze_text("Okay I understand")[0], "Calm words")
        self.assertEqual(analyze_text("The weather is mild")[0], "Neutral")


class TestNormalization(unittest.TestCase):
    def setUp(self):
        # importing calibration needs mediapipe, librosa and sounddevice
        import calibration
        self.cal = calibration

    def test_zscore_of_baseline_mean_is_zero(self):
        baseline = {"x": {"mean": 10.0, "std": 2.0}}
        z = self.cal.normalize_features({"x": 10.0}, baseline)
        self.assertAlmostEqual(z["x"], 0.0)

    def test_zscore_one_std_away(self):
        baseline = {"x": {"mean": 10.0, "std": 2.0}}
        self.assertAlmostEqual(self.cal.normalize_features({"x": 12.0}, baseline)["x"], 1.0)

    def test_zero_std_does_not_explode(self):
        baseline = {"x": {"mean": 10.0, "std": 0.0}}
        z = self.cal.normalize_features({"x": 10.5}, baseline)["x"]
        self.assertAlmostEqual(z, 1.0)   # std floor = 5% of the mean

    def test_none_inputs(self):
        self.assertIsNone(self.cal.normalize_features(None, {"x": {"mean": 1, "std": 1}}))
        self.assertEqual(self.cal.stress_score_from_zscores(None), 0.0)

    def test_stress_is_mean_of_absolute_values(self):
        self.assertAlmostEqual(self.cal.stress_score_from_zscores({"a": -2.0, "b": 2.0}), 2.0)

    def test_generic_baselines_have_matching_keys(self):
        self.assertEqual(set(GENERIC_FACE_BASELINE), {"left_ear", "right_ear", "mouth_openness", "brow_position"})
        self.assertEqual(set(GENERIC_VOCAL_BASELINE), {"pitch_mean", "pitch_std", "energy_mean", "energy_std"})


class TestStorage(unittest.TestCase):
    def test_log_and_read_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "test.db")
            storage.init_db(path)
            storage.log_session_start("s1", {"a": 1}, {"b": 2}, path)
            storage._log_conn = None
            storage.log_reading("s1", 1.0, 2.0, 1.5, "Happy", "Calm", "hello", "Neutral", 1.1, 2.2, path)
            storage._log_conn.close()
            storage._log_conn = None
            import sqlite3
            check = sqlite3.connect(path)
            row = check.execute(
                "SELECT transcript, tension, generic_face_stress, generic_vocal_stress FROM readings").fetchone()
            check.close()
            self.assertEqual(row, ("hello", "Neutral", 1.1, 2.2))

    def test_old_database_is_upgraded(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "old.db")
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE readings (id INTEGER PRIMARY KEY, session_id TEXT, timestamp TEXT, "
                         "face_stress REAL, vocal_stress REAL, combined_stress REAL, face_emotion TEXT, audio_emotion TEXT)")
            conn.commit()
            conn.close()
            storage.init_db(path)
            check = sqlite3.connect(path)
            cols = [r[1] for r in check.execute("PRAGMA table_info(readings)")]
            check.close()
            for col in ("transcript", "tension", "generic_face_stress", "generic_vocal_stress"):
                self.assertIn(col, cols)


class TestSegmenter(unittest.TestCase):
    RATE = 22050
    BLOCK = 2205   # 0.1 second

    def block(self, loud):
        level = 0.03 if loud else 0.0003
        return (np.random.randn(self.BLOCK) * level).astype("float32")

    def run_blocks(self, pattern):
        seg = UtteranceSegmenter(self.RATE)
        events = []
        for loud in pattern:
            events += seg.feed(self.block(loud))
        return events

    def test_sentence_gives_partial_then_final(self):
        events = self.run_blocks([False] * 10 + [True] * 40 + [False] * 12)
        kinds = [k for k, _ in events]
        self.assertIn("partial", kinds)
        self.assertEqual(kinds.count("final"), 1)
        self.assertEqual(kinds[-1], "final")
        final_audio = [a for k, a in events if k == "final"][0]
        self.assertGreater(len(final_audio), 3.5 * self.RATE)

    def test_short_click_is_cleared_not_transcribed(self):
        events = self.run_blocks([False] * 10 + [True] + [False] * 12)
        self.assertEqual([k for k, _ in events], ["clear"])

    def test_two_sentences_give_two_finals(self):
        pattern = [False] * 5 + [True] * 20 + [False] * 10 + [True] * 20 + [False] * 10
        kinds = [k for k, _ in self.run_blocks(pattern)]
        self.assertEqual(kinds.count("final"), 2)

    def test_short_pause_does_not_split_a_sentence(self):
        pattern = [False] * 5 + [True] * 15 + [False] * 4 + [True] * 15 + [False] * 10
        kinds = [k for k, _ in self.run_blocks(pattern)]
        self.assertEqual(kinds.count("final"), 1)

    def test_very_long_speech_is_cut_at_the_limit(self):
        events = self.run_blocks([False] * 5 + [True] * 200)
        finals = [a for k, a in events if k == "final"]
        self.assertGreaterEqual(len(finals), 1)
        self.assertLessEqual(len(finals[0]), 15.2 * self.RATE)

    def test_nan_block_is_safe(self):
        seg = UtteranceSegmenter(self.RATE)
        seg.feed(np.full(self.BLOCK, np.nan, dtype="float32"))


if __name__ == "__main__":
    unittest.main()
