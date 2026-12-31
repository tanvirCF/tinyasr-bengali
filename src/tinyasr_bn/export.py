"""Export and re-import the quantized ``.tzf.gz`` files that the TinyASR runtime loads."""

from __future__ import annotations

import gzip
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

from .checkpoints import load_state
from .config import LANG
from .paths import Workspace


def export_runtime(workspace: Workspace, checkpoint: Path, target: Path) -> None:
    """Write a checkpoint as an INT4 runtime model with the upstream exporter."""
    sys.path.insert(0, str(workspace.train_code))
    model_io = importlib.import_module("model_io")
    # The pinned release imports this helper but does not ship it:
    # https://huggingface.co/TelegramMessenger/TinyASR/discussions/1
    if not hasattr(model_io, "load_model_state"):
        model_io.load_model_state = lambda path: load_state(Path(path))
    exporter = importlib.import_module("export_tzf_zapformer")

    target.parent.mkdir(parents=True, exist_ok=True)
    raw = target.with_suffix("")
    exporter.export_zap(
        str(checkpoint),
        str(workspace.tokenizer),
        str(raw),
        langs=[LANG],
        own_pieces=LANG,
        use_int8=False,
        use_int4=True,
    )
    # A fixed timestamp makes identical weights produce identical files.
    with (
        raw.open("rb") as source,
        target.open("wb") as sink,
        gzip.GzipFile(filename="", fileobj=sink, mode="wb", compresslevel=9, mtime=0) as packed,
    ):
        shutil.copyfileobj(source, packed)
    raw.unlink()


def dequantize(workspace: Workspace, runtime_model: Path, output_dir: Path) -> Path:
    """Expand a ``.tzf.gz`` file, so the exact exported weights can be scored."""
    target = output_dir / "model.dequantized.safetensors"
    target.unlink(missing_ok=True)
    script = workspace.train_code / "dequantize.py"
    command = [sys.executable, script, runtime_model, "--output-dir", output_dir]
    subprocess.run([*map(str, command), "--training-layout"], check=True)
    return target
