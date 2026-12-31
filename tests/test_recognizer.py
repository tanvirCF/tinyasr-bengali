"""The greedy search, on a scripted model: each frame predicts a fixed token and skip."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tinyasr_bn.recognizer import END_OF_UTTERANCE, MAX_TOKENS_PER_FRAME, Recognizer  # noqa: E402

VOCAB, DURATIONS = 20, [0, 1, 2]


def search(script: list[list[tuple[int, int]]]) -> list[list[int]]:
    """``script[clip][frame]`` is the (token, duration) that the model predicts there."""
    size = VOCAB + len(DURATIONS)
    lengths = torch.tensor([len(clip) for clip in script])
    frames = torch.zeros(len(script), int(lengths.max()), size)
    for i, clip in enumerate(script):
        for t, (token, duration) in enumerate(clip):
            frames[i, t, token] = 5
            frames[i, t, VOCAB + DURATIONS.index(duration)] = 5
    recognizer = Recognizer.__new__(Recognizer)
    recognizer.device = torch.device("cpu")
    recognizer.durations = DURATIONS
    recognizer._predict = lambda history: torch.zeros(len(history), size)
    recognizer.model = SimpleNamespace(
        decoder=SimpleNamespace(context_size=6),
        joiner=SimpleNamespace(
            encoder_proj=lambda x: x,
            output_linear=lambda h: h[:, :VOCAB],
            duration_linear=lambda h: h[:, VOCAB:],
        ),
    )
    return recognizer._search(frames, lengths)


def test_durations_skip_frames_and_clips_end_independently():
    assert search([[(3, 1), (4, 2), (5, 1), (6, 1)], [(7, 1), (0, 1)]]) == [[3, 4, 6], [7]]


def test_blank_always_advances():
    assert search([[(0, 0), (3, 1)]]) == [[3]]


def test_a_frame_cannot_emit_forever():
    assert search([[(3, 0), (0, 1)]]) == [[3] * MAX_TOKENS_PER_FRAME]


def test_end_of_utterance_is_not_text():
    assert search([[(3, 1), (END_OF_UTTERANCE, 1)]]) == [[3]]
