"""Chạy: python -m pytest test_vi_segments.py"""
from types import SimpleNamespace

import numpy as np

from ai_engine import VAD_WINDOW, merge_vi_tokens, split_speech


class FakeVad:
    """Giống sherpa-onnx: start tính bằng mẫu, pop() trả None, đoạn cuối chỉ có sau flush()."""

    def __init__(self):
        self.queue, self.fed, self.sizes = [], 0, []

    def reset(self):
        self.__init__()

    def accept_waveform(self, samples):
        self.sizes.append(len(samples))
        self.fed += len(samples)
        if self.fed == VAD_WINDOW * 100:
            self.queue.append(SimpleNamespace(start=16000, samples=[0.0] * 8000))

    def flush(self):
        self.queue.append(SimpleNamespace(start=48000, samples=[0.0] * 1600))

    def empty(self):
        return not self.queue

    @property
    def front(self):
        return self.queue[0]

    def pop(self):
        self.queue.pop(0)


def test_split_speech_returns_seconds_and_keeps_the_last_segment():
    vad = FakeVad()
    chunks = split_speech(vad, np.zeros(16000 * 4, dtype=np.float32))
    assert [(c.start, len(c.samples)) for c in chunks] == [(1.0, 8000), (3.0, 1600)]
    assert max(vad.sizes) <= VAD_WINDOW


def test_split_speech_of_empty_audio_does_not_fail():
    assert len(split_speech(FakeVad(), np.zeros(0, dtype=np.float32))) == 1


def test_merge_vi_tokens_follows_model_boundaries():
    tokens = [" M", "Ư", "ỜI", " B", "ỐN", " ", "QH", "\u2581ĐI"]
    words = merge_vi_tokens(tokens, [0, 1, 2, 3, 4, 5, 6, 7], 10)
    assert [w["word"] for w in words] == ["mười", "bốn", "qh", "đi"]
    assert (words[0]["start"], words[0]["end"]) == (10, 13)
    assert words[-1]["end"] == 17.2
