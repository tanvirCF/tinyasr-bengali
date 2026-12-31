import io
import tarfile

import numpy as np
import pytest
import soundfile as sf

from tinyasr_bn.data.audio import SAMPLE_RATE, extract_clips
from tinyasr_bn.data.corpora import Clip, exclude_overlap, read_common_voice_tsv


def test_held_out_sentences_and_speakers_leave_the_training_set():
    train = [Clip("a", "এক", "s1"), Clip("b", "দুই", "s2"), Clip("c", "তিন", "s3")]
    held_out = [Clip("x", "এক", "s9"), Clip("y", "চার", "s2")]
    assert [c.stem for c in exclude_overlap(train, held_out)] == ["c"]


def test_missing_speaker_labels_do_not_count_as_a_shared_speaker():
    assert exclude_overlap([Clip("a", "এক")], [Clip("x", "দুই")]) == [Clip("a", "এক")]


def test_rejected_common_voice_clips_are_skipped(tmp_path):
    path = tmp_path / "other.tsv"
    path.write_text(
        "client_id\tpath\tsentence\tup_votes\tdown_votes\n"
        "s1\tgood.mp3\tএক\t0\t0\n"
        "s2\tbad.mp3\tদুই\t0\t1\n"
    )
    assert read_common_voice_tsv(path) == [Clip("good", "এক", "s1")]


@pytest.fixture
def archive(tmp_path):
    def wav(rate, channels):
        buffer = io.BytesIO()
        sf.write(buffer, np.zeros((rate * 2, channels)), rate, format="WAV")
        return buffer.getvalue()

    members = {
        "x/a.wav": wav(48_000, 2),
        "../../b.wav": wav(16_000, 1),
        "x/skip.wav": wav(16_000, 1),
        "x/broken.wav": b"not audio",
    }
    path = tmp_path / "clips.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return path


def test_extract_converts_wanted_clips_and_stays_inside_the_target(archive, tmp_path):
    target = tmp_path / "deep" / "er" / "audio"
    clips = dict(extract_clips(archive, {"a", "b", "broken"}, target))
    assert clips == pytest.approx({"a": 2.0, "b": 2.0}, abs=0.01)
    assert sorted(p.name for p in target.iterdir()) == ["a.flac", "b.flac"]
    info = sf.info(target / "a.flac")
    assert (info.samplerate, info.channels) == (SAMPLE_RATE, 1)
