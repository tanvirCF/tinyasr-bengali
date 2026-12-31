"""Publish packaged artifacts as a Hugging Face model."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from huggingface_hub import HfApi

# Transcripts and logs stay in the backup; they are of no use to people who load the model.
PRIVATE_PATTERNS = ["transcripts/**", "logs/**"]


class NotAnImprovementError(RuntimeError):
    """The fine-tuned model does not beat the original."""


def check_improvement(metrics: dict[str, dict]) -> tuple[float, float]:
    """Compare the INT4 models, which are what applications load, by their mean WER."""
    base, tuned = (
        mean(corpus["wer"] for corpus in metrics[name].values())
        for name in ("base_int4", "finetuned_int4")
    )
    if tuned >= base:
        raise NotAnImprovementError(f"mean WER {tuned:.2f} is not below the original's {base:.2f}")
    return base, tuned


def publish(artifacts: Path, repo_id: str, private: bool) -> str:
    """Upload the artifacts and return the model URL."""
    run = json.loads((artifacts / "run.json").read_text())
    base, tuned = check_improvement(run["metrics"])
    api = HfApi()
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=artifacts,
        ignore_patterns=PRIVATE_PATTERNS,
        commit_message=f"{run['config']['name']}: mean WER {base:.2f} -> {tuned:.2f}",
    )
    return f"https://huggingface.co/{repo_id}"
