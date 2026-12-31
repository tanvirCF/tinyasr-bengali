"""Collect a finished run into the folder that is backed up and published."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from string import Template

from .config import LANG, RunConfig
from .paths import Workspace

CARD_TEMPLATE = Path(__file__).parent / "templates/model_card.md"
CORPUS_TITLES = {
    "fleurs": "FLEURS (bn_in, test)",
    "common_voice": "Common Voice 17.0 (bn, test)",
}
MODEL_TITLES = {
    "base_float32": "TinyASR, float32",
    "base_int4": "TinyASR, INT4",
    "finetuned_float32": "This model, float32",
    "finetuned_int4": "**This model, INT4**",
}


def results_table(metrics: dict[str, dict]) -> str:
    corpora = list(next(iter(metrics.values())))
    lines = [
        "| Model | " + " | ".join(CORPUS_TITLES[c] for c in corpora) + " |",
        "| --- |" + " ---: |" * len(corpora),
    ]
    for name, scores in metrics.items():
        cells = (f"{scores[c]['wer']:.2f} / {scores[c]['cer']:.2f}" for c in corpora)
        lines.append(f"| {MODEL_TITLES[name]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_model_card(run: dict) -> str:
    train, data = run["config"]["train"], run["config"]["data"]
    hours = {name: splits["train"] for name, splits in run["hours"].items()}
    template = Template(CARD_TEMPLATE.read_text(encoding="utf-8"))
    return template.substitute(
        results=results_table(run["metrics"]),
        fleurs_clips=run["metrics"]["finetuned_int4"]["fleurs"]["clips"],
        common_voice_clips=run["metrics"]["finetuned_int4"]["common_voice"]["clips"],
        fleurs_hours=f"{hours['fleurs']:.0f}",
        common_voice_hours=f"{hours['common_voice']:.0f}",
        fleurs_share=f"{100 * data['fleurs']['weight']:.0f}",
        common_voice_share=f"{100 * data['common_voice']['weight']:.0f}",
        steps=train["steps"],
        qat_steps=run["config"]["qat"]["steps"],
        base_revision=run["config"]["upstream"]["revision"],
        commit=run["commit"],
        source=run["source"],
    )


def package(
    config: RunConfig, workspace: Workspace, hours: dict, metrics: dict, source: str, commit: str
) -> None:
    """Write weights, tokenizer, metrics and model card into ``workspace.artifacts``."""
    target = workspace.float_model.parent
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(workspace.averaged_checkpoint, workspace.float_model)
    for name in ("config.json", "tokens.json"):
        shutil.copy2(workspace.base_checkpoint.parent / name, target / name)
    shutil.copytree(workspace.tokenizer / LANG, target / "tokenizer" / LANG, dirs_exist_ok=True)
    shutil.copy2(workspace.upstream / "LICENSE", workspace.artifacts / "LICENSE")

    run = {
        "source": source,
        "commit": commit,
        "config": asdict(config),
        "hours": hours,
        "metrics": metrics,
    }
    (workspace.artifacts / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    (workspace.artifacts / "README.md").write_text(render_model_card(run), encoding="utf-8")
    for experiment in (workspace.float_exp, workspace.qat_exp):
        for folder in ("log", "tensorboard"):
            logs = workspace.artifacts / "logs" / experiment.name / folder
            shutil.copytree(experiment / folder, logs, dirs_exist_ok=True)
