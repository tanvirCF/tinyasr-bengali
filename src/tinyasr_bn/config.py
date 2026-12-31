"""Typed run configuration, loaded from a YAML file in ``configs/``."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

LANG = "bn"


@dataclass(frozen=True)
class UpstreamConfig:
    """Pinned revisions of everything this project does not own."""

    repo: str
    revision: str
    icefall_revision: str


@dataclass(frozen=True)
class FleursConfig:
    repo: str
    revision: str
    weight: float
    max_train_clips: int | None = None


@dataclass(frozen=True)
class CommonVoiceConfig:
    repo: str
    revision: str
    weight: float
    #: Shards of clips that were recorded but not yet voted on by the community.
    other_shards: tuple[int, ...] = ()
    max_train_clips: int | None = None


@dataclass(frozen=True)
class DataConfig:
    fleurs: FleursConfig
    common_voice: CommonVoiceConfig
    dev_clips_per_corpus: int
    test_clips_per_corpus: int | None = None
    min_seconds: float = 1.0
    max_seconds: float = 30.0


@dataclass(frozen=True)
class TrainConfig:
    start_step: int
    steps: int
    cooldown: int
    lr_scale: float
    #: Seconds of audio per GPU and step.
    max_duration: int
    save_every: int
    precision: str
    num_workers: int
    average_last: int

    @property
    def end_step(self) -> int:
        return self.start_step + self.steps

    def checkpoint_steps(self) -> list[int]:
        """Steps whose checkpoints are averaged into the final float32 model."""
        saved = [
            s for s in range(self.start_step + 1, self.end_step + 1) if s % self.save_every == 0
        ]
        return saved[-self.average_last :]


@dataclass(frozen=True)
class QatConfig:
    steps: int
    save_every: int
    lr_scale: float


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int
    upstream: UpstreamConfig
    data: DataConfig
    train: TrainConfig
    qat: QatConfig

    def __post_init__(self) -> None:
        train, qat = self.train, self.qat
        if train.precision not in {"fp16", "bf16"}:
            raise ValueError(f"train.precision must be fp16 or bf16, not {train.precision!r}")
        if not 0 < train.cooldown <= train.steps:
            raise ValueError("train.cooldown must be between 1 and train.steps")
        if train.end_step % train.save_every:
            raise ValueError("train.start_step + train.steps must be a multiple of save_every")
        if len(train.checkpoint_steps()) < train.average_last:
            raise ValueError("train.average_last asks for more checkpoints than the run saves")
        if (train.end_step + qat.steps) % qat.save_every:
            raise ValueError("the final QAT step must be a multiple of qat.save_every")


def _build(cls: type, raw: dict[str, Any], where: str) -> Any:
    """Build a config dataclass, rejecting unknown and missing keys."""
    known = {f.name for f in fields(cls)}
    if unknown := raw.keys() - known:
        raise ValueError(f"Unknown keys in {where}: {sorted(unknown)}")
    hints = get_type_hints(cls)
    values = {}
    for key, value in raw.items():
        if is_dataclass(hints[key]):
            value = _build(hints[key], value, f"{where}.{key}")
        elif isinstance(value, list):
            value = tuple(value)
        values[key] = value
    try:
        return cls(**values)
    except TypeError as error:
        raise ValueError(f"Invalid section {where}: {error}") from error


def load_config(path: Path) -> RunConfig:
    return _build(RunConfig, yaml.safe_load(path.read_text(encoding="utf-8")), path.name)
