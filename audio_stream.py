# audio_stream.py - ONE microphone stream shared by the emotion model and speech-to-text
import queue
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 22050
BLOCK_SAMPLES = 2205          # 0.1 second per block


class AudioHub:
    def __init__(self, sample_rate=SAMPLE_RATE, block_samples=BLOCK_SAMPLES):
        self.sample_rate = sample_rate
        self.block_samples = block_samples
        self.emotion_queue = queue.Queue(maxsize=600)   # up to 60 s of audio
        self.stt_queue = queue.Queue(maxsize=600)
        self._stream = None

    def _callback(self, indata, frames, time_info, status):
        chunk = np.array(indata[:, 0], dtype="float32", copy=True)
        for q in (self.emotion_queue, self.stt_queue):
            try:
                q.put_nowait(chunk)
            except queue.Full:            # drop the oldest block, never block the mic
                try:
                    q.get_nowait()
                    q.put_nowait(chunk)
                except (queue.Empty, queue.Full):
                    pass

    def start(self):
        self._stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32",
                                      blocksize=self.block_samples, callback=self._callback)
        self._stream.start()
        return self

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
