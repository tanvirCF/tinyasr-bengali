"""Convert archived clips to the 16 kHz mono files the trainer expects."""

from __future__ import annotations

import io
import os
import tarfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

SAMPLE_RATE = 16_000


def _convert(job: tuple[bytes, Path]) -> tuple[Path, float] | None:
    """Decode one clip and store it as FLAC; ``None`` marks an unreadable clip."""
    import soundfile as sf
    import soxr

    payload, target = job
    try:
        samples, rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        return None
    mono = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        mono = soxr.resample(mono, rate, SAMPLE_RATE)
    sf.write(target, mono, SAMPLE_RATE, subtype="PCM_16")
    return target, len(mono) / SAMPLE_RATE


def extract_clips(archive: Path, wanted: set[str], target_dir: Path) -> Iterator[tuple[str, float]]:
    """Convert the ``wanted`` clips of a tar archive, yielding ``(stem, seconds)``.

    Members are read by name only and written to names we choose, so archive paths cannot
    escape ``target_dir``.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    workers = os.cpu_count() or 1

    def jobs() -> Iterator[tuple[bytes, Path]]:
        with tarfile.open(archive, "r|*") as tar:
            for member in tar:
                stem = Path(member.name).stem
                if member.isfile() and stem in wanted:
                    yield tar.extractfile(member).read(), target_dir / f"{stem}.flac"

    with ProcessPoolExecutor(workers) as pool:
        # Batches bound how much undecoded audio is held in memory.
        for batch in batched(jobs(), workers * 32):
            for result in pool.map(_convert, batch, chunksize=8):
                if result is not None:
                    yield result[0].stem, result[1]
