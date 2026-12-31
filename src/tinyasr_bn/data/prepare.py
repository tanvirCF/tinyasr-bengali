"""Build the manifests that the upstream trainer and our evaluation read."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from ..config import LANG, RunConfig
from ..paths import Workspace
from .corpora import Utterance, load_common_voice, load_fleurs


def write_manifest(utterances: list[Utterance], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for utterance in utterances:
            file.write(json.dumps(utterance.to_json(), ensure_ascii=False) + "\n")


def _to_cuts(manifest: Path, cuts: Path, workspace: Workspace) -> None:
    cuts.unlink(missing_ok=True)
    script = workspace.train_code / "prepare_cuts.py"
    command = [sys.executable, script, "--input", manifest, "--lang", LANG, "--out-cuts", cuts]
    subprocess.run([str(part) for part in command], check=True)


def prepare_data(config: RunConfig, workspace: Workspace) -> dict[str, dict[str, float]]:
    """Download, convert and index both corpora; returns hours per corpus and split."""
    audio_dir = workspace.data / "audio"
    data = config.data
    corpora = [
        load_fleurs(data.fleurs, data, audio_dir, config.seed),
        load_common_voice(data.common_voice, data, audio_dir, config.seed),
    ]
    mix, dev = {}, []
    for corpus in corpora:
        write_manifest(corpus.test, workspace.test_manifest(corpus.name))
        manifest = workspace.data / f"train_{corpus.name}.jsonl"
        cuts = manifest.with_suffix(".cuts.jsonl.gz")
        write_manifest(corpus.train, manifest)
        _to_cuts(manifest, cuts, workspace)
        mix[str(cuts.resolve())] = corpus.weight
        dev += corpus.dev
    dev_manifest = workspace.data / "dev.jsonl"
    write_manifest(dev, dev_manifest)
    _to_cuts(dev_manifest, workspace.dev_cuts, workspace)
    workspace.mix.write_text(json.dumps(mix, indent=2) + "\n", encoding="utf-8")
    return {
        corpus.name: {
            split: round(sum(u.seconds for u in getattr(corpus, split)) / 3600, 2)
            for split in ("train", "dev", "test")
        }
        for corpus in corpora
    }
