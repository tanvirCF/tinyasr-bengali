"""Drive the upstream trainer: float32 fine-tuning, then quantization-aware training."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .checkpoints import average_checkpoints
from .config import LANG, RunConfig
from .export import export_runtime
from .paths import Workspace


def write_recipe(config: RunConfig, workspace: Workspace, save_every: int) -> Path:
    """Derive our recipe from the upstream one, so the architecture always matches the weights."""
    recipe = json.loads((workspace.train_code / "recipes/zapformer_c6.json").read_text())
    recipe["args"].update(
        {
            "use-fp16": int(config.train.precision == "fp16"),
            "use-bf16": int(config.train.precision == "bf16"),
            "num-workers": config.train.num_workers,
            "keep-last-k": config.train.average_last,
            "seed": config.seed,
            # The trainer refuses to save more often than it averages.
            "average-period": min(int(recipe["args"]["average-period"]), save_every),
        }
    )
    path = workspace.root / "recipe.json"
    path.write_text(json.dumps(recipe, indent=2) + "\n")
    return path


def _run_trainer(
    config: RunConfig,
    workspace: Workspace,
    gpus: str,
    *extra: object,
    exp_dir: Path,
    init: Path,
    start_step: int,
    end_step: int,
    cooldown: int,
    lr_scale: float,
    save_every: int,
) -> None:
    options = {
        "--icefall-root": workspace.icefall,
        "--config": write_recipe(config, workspace, save_every),
        "--exp-dir": exp_dir,
        "--init": init,
        "--tok-dir": workspace.tokenizer,
        "--mix": workspace.mix,
        "--dev": workspace.dev_cuts,
        "--langs": LANG,
        "--gpus": gpus,
        "--start-step": start_step,
        "--end-step": end_step,
        "--cooldown": cooldown,
        "--lr-scale": lr_scale,
        "--save-every": save_every,
        "--max-duration": config.train.max_duration,
    }
    arguments = [part for option in options.items() for part in option]
    command = [sys.executable, workspace.train_code / "run.py", *arguments, *extra]
    subprocess.run([str(part) for part in command], check=True)


def finetune(config: RunConfig, workspace: Workspace, gpus: str) -> None:
    """Fine-tune the original float32 checkpoint and average the last checkpoints."""
    train = config.train
    _run_trainer(
        config,
        workspace,
        gpus,
        exp_dir=workspace.float_exp,
        init=workspace.base_checkpoint,
        start_step=train.start_step,
        end_step=train.end_step,
        cooldown=train.cooldown,
        lr_scale=train.lr_scale,
        save_every=train.save_every,
    )
    checkpoints = [workspace.float_exp / f"checkpoint-{s}.pt" for s in train.checkpoint_steps()]
    average_checkpoints(checkpoints, workspace.averaged_checkpoint)


def quantize(config: RunConfig, workspace: Workspace, gpus: str) -> None:
    """Continue training with simulated INT4 weights, then export the runtime model."""
    start, end = config.train.end_step, config.train.end_step + config.qat.steps
    _run_trainer(
        config,
        workspace,
        gpus,
        "--qat",
        exp_dir=workspace.qat_exp,
        init=workspace.averaged_checkpoint,
        start_step=start,
        end_step=end,
        cooldown=config.qat.steps,
        lr_scale=config.qat.lr_scale,
        save_every=config.qat.save_every,
    )
    export_runtime(workspace, workspace.qat_exp / f"checkpoint-{end}.pt", workspace.runtime_model)
