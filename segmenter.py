# segmenter.py - Cuts a continuous audio stream into spoken sentences (utterances)
#
# Feed it 0.1 second blocks. It tells you:
#   ("partial", audio)  while someone is still talking (so text can appear live)
#   ("final", audio)    when they pause (a complete sentence)
from collections import deque
import numpy as np


class UtteranceSegmenter:
    def __init__(self, sample_rate=22050, block_sec=0.1, min_threshold=0.0015, noise_ratio=2.5,
                 end_silence_sec=0.7, partial_every_sec=1.5, max_sec=15.0,
                 min_speech_sec=0.4, preroll_sec=0.3, partial_window_sec=10.0):
        self.min_threshold = min_threshold
        self.noise_ratio = noise_ratio
        self.end_blocks = max(1, round(end_silence_sec / block_sec))
        self.partial_blocks = max(1, round(partial_every_sec / block_sec))
        self.max_blocks = max(1, round(max_sec / block_sec))
        self.min_speech_blocks = max(1, round(min_speech_sec / block_sec))
        self.partial_window_blocks = max(1, round(partial_window_sec / block_sec))
        self.preroll = deque(maxlen=max(1, round(preroll_sec / block_sec)))
        self.noise = 0.0008          # running estimate of the room's background level
        self._reset()

    def _reset(self):
        self.blocks = []
        self.in_speech = False
        self.silence = 0
        self.speech_blocks = 0
        self.since_partial = 0

    def feed(self, block):
        """Add one block of audio. Returns a list of (kind, audio) events."""
        events = []
        rms = float(np.sqrt(np.mean(np.square(block))))
        if not np.isfinite(rms):
            rms = 0.0
        voiced = rms > max(self.min_threshold, self.noise * self.noise_ratio)

        if not self.in_speech:
            if voiced:
                self.in_speech = True
                self.blocks = list(self.preroll) + [block]
                self.speech_blocks = 1
                self.silence = 0
                self.since_partial = 0
                self.preroll.clear()
            else:
                self.noise = min(0.01, 0.95 * self.noise + 0.05 * rms)
                self.preroll.append(block)
            return events

        self.blocks.append(block)
        if voiced:
            self.speech_blocks += 1
            self.silence = 0
        else:
            self.silence += 1
        self.since_partial += 1

        if self.silence >= self.end_blocks or len(self.blocks) >= self.max_blocks:
            if self.speech_blocks >= self.min_speech_blocks:
                events.append(("final", np.concatenate(self.blocks)))
            else:
                events.append(("clear", None))
            self._reset()
        elif self.since_partial >= self.partial_blocks and self.speech_blocks >= self.min_speech_blocks:
            self.since_partial = 0
            events.append(("partial", np.concatenate(self.blocks[-self.partial_window_blocks:])))
        return events
