"""Fetch the pinned TinyASR release and icefall, and lay them out for training."""

from __future__ import annotations

import shutil
import subprocess

from huggingface_hub import snapshot_download

from .config import LANG, UpstreamConfig
from .paths import Workspace

ICEFALL_URL = "https://github.com/k2-fsa/icefall.git"
# icefall/transformer_lm/scaling.py is a symlink into the second folder.
ICEFALL_FOLDERS = ("icefall", "egs/librispeech/ASR/pruned_transducer_stateless2")


def fetch_upstream(config: UpstreamConfig, workspace: Workspace) -> None:
    """Download the Bengali weights, the training code and icefall."""
    snapshot_download(
        config.repo,
        revision=config.revision,
        local_dir=workspace.upstream,
        allow_patterns=[
            "train/**",
            f"checkpoints/float32/{LANG}/**",
            f"models/{LANG}.tzf.gz",
        ],
    )
    _stage_tokenizer(workspace)
    if not workspace.icefall.exists():
        _fetch_icefall(config.icefall_revision, workspace)


def _stage_tokenizer(workspace: Workspace) -> None:
    """Copy the tokenizer to ``<dir>/bn``.

    The Bengali pack stores it under ``tok_bn``, while the training code looks it up by
    language code.
    """
    source = workspace.base_checkpoint.parent / "tokenizer" / f"tok_{LANG}"
    shutil.copytree(source, workspace.tokenizer / LANG, dirs_exist_ok=True)


def _fetch_icefall(revision: str, workspace: Workspace) -> None:
    """Check out only the ``icefall`` package and the recipe folder it links into."""
    partial = workspace.icefall.with_suffix(".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(partial), *args], check=True)

    git("init", "--quiet")
    git("remote", "add", "origin", ICEFALL_URL)
    git("sparse-checkout", "set", *ICEFALL_FOLDERS)
    git("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", revision)
    git("checkout", "--quiet", "FETCH_HEAD")
    partial.rename(workspace.icefall)
