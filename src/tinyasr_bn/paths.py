"""Where a run keeps its files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Workspace:
    """Layout of a run's scratch directory and of the artifacts it hands over."""

    root: Path
    artifacts: Path

    @property
    def upstream(self) -> Path:
        return self.root / "upstream"

    @property
    def train_code(self) -> Path:
        return self.upstream / "train"

    @property
    def icefall(self) -> Path:
        return self.root / "icefall"

    @property
    def tokenizer(self) -> Path:
        return self.root / "tokenizer"

    @property
    def base_checkpoint(self) -> Path:
        return self.upstream / "checkpoints/float32/bn/model.safetensors"

    @property
    def base_runtime(self) -> Path:
        return self.upstream / "models/bn.tzf.gz"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def mix(self) -> Path:
        return self.data / "mix.json"

    @property
    def dev_cuts(self) -> Path:
        return self.data / "dev.jsonl.gz"

    def test_manifest(self, corpus: str) -> Path:
        return self.data / f"test_{corpus}.jsonl"

    @property
    def float_exp(self) -> Path:
        return self.root / "exp/float"

    @property
    def qat_exp(self) -> Path:
        return self.root / "exp/qat"

    @property
    def averaged_checkpoint(self) -> Path:
        return self.float_exp / "averaged.safetensors"

    @property
    def runtime_model(self) -> Path:
        return self.artifacts / "models/bn.tzf.gz"

    @property
    def float_model(self) -> Path:
        return self.artifacts / "checkpoints/float32/bn/model.safetensors"

    @property
    def metrics(self) -> Path:
        return self.artifacts / "metrics.json"
