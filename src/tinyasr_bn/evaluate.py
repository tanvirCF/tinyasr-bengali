"""Score checkpoints on the held-out test sets."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import jiwer
import soundfile as sf
import torch

from .data.text import normalize_for_scoring
from .export import dequantize
from .paths import Workspace
from .recognizer import Recognizer


@dataclass(frozen=True)
class Score:
    """Error rates in percent, ignoring punctuation and case."""

    wer: float
    cer: float
    clips: int


def _batches(rows: list[dict[str, str]], max_seconds: float) -> Iterator[list[dict]]:
    """Group clips of similar length, padded size up to ``max_seconds``."""
    timed = sorted(((sf.info(row["audio"]).duration, row) for row in rows), key=lambda x: x[0])
    batch: list[dict] = []
    for seconds, row in timed:
        if batch and seconds * (len(batch) + 1) > max_seconds:
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


def score(references: list[str], hypotheses: list[str]) -> Score:
    pairs = [
        (normalize_for_scoring(r), normalize_for_scoring(h))
        for r, h in zip(references, hypotheses, strict=True)
    ]
    pairs = [(r, h) for r, h in pairs if r]
    refs, hyps = map(list, zip(*pairs, strict=True))
    return Score(
        wer=round(100 * jiwer.wer(refs, hyps), 2),
        cer=round(100 * jiwer.cer(refs, hyps), 2),
        clips=len(refs),
    )


def evaluate_checkpoint(
    workspace: Workspace,
    checkpoint: Path,
    manifests: dict[str, Path],
    output_dir: Path,
    device: str,
    max_batch_seconds: float = 240,
) -> dict[str, Score]:
    """Transcribe every manifest, keep the transcripts, and return the scores."""
    recognizer = Recognizer(workspace, checkpoint, device)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    for corpus, manifest in manifests.items():
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        results = []
        for batch in _batches(rows, max_batch_seconds):
            audio = [torch.from_numpy(sf.read(row["audio"], dtype="float32")[0]) for row in batch]
            for row, hypothesis in zip(batch, recognizer.transcribe(audio), strict=True):
                results.append(
                    {"id": row["id"], "reference": row["text"], "hypothesis": hypothesis}
                )
        scores[corpus] = score(
            [r["reference"] for r in results], [r["hypothesis"] for r in results]
        )
        with (output_dir / f"{corpus}.jsonl").open("w", encoding="utf-8") as file:
            for result in results:
                file.write(json.dumps(result, ensure_ascii=False) + "\n")
    return scores


def evaluate_all(workspace: Workspace, corpora: list[str], device: str) -> dict[str, dict]:
    """Compare base and fine-tuned models, both as float32 and as exported INT4."""
    manifests = {corpus: workspace.test_manifest(corpus) for corpus in corpora}
    expanded = workspace.root / "dequantized"
    models = {
        "base_float32": workspace.base_checkpoint,
        "base_int4": dequantize(workspace, workspace.base_runtime, expanded / "base"),
        "finetuned_float32": workspace.averaged_checkpoint,
        "finetuned_int4": dequantize(workspace, workspace.runtime_model, expanded / "finetuned"),
    }
    metrics = {}
    for name, checkpoint in models.items():
        output_dir = workspace.artifacts / "transcripts" / name
        scores = evaluate_checkpoint(workspace, checkpoint, manifests, output_dir, device)
        metrics[name] = {corpus: asdict(value) for corpus, value in scores.items()}
        print(name, metrics[name], flush=True)
    return metrics
