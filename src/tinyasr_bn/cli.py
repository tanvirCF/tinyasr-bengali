"""Command line interface: ``tinyasr-bn --help``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import RunConfig, load_config
from .paths import Workspace


def _all_gpus() -> str:
    import torch

    if not (count := torch.cuda.device_count()):
        raise SystemExit("Training needs an NVIDIA GPU")
    return ",".join(map(str, range(count)))


def _run(args: argparse.Namespace) -> None:
    """Fetch, prepare, fine-tune, quantize, evaluate and package."""
    # Imported here because the other commands work without the training dependencies.
    from .data.prepare import prepare_data
    from .evaluate import evaluate_all
    from .package import package
    from .train import finetune, quantize
    from .upstream import fetch_upstream

    config: RunConfig = load_config(args.config)
    workspace = Workspace(args.workspace.resolve(), args.artifacts.resolve())
    gpus = _all_gpus()
    fetch_upstream(config.upstream, workspace)
    hours = prepare_data(config, workspace)
    print("Hours of speech:", json.dumps(hours), flush=True)
    finetune(config, workspace, gpus)
    quantize(config, workspace, gpus)
    metrics = evaluate_all(workspace, list(hours), "cuda")
    package(config, workspace, hours, metrics, args.source, args.commit)


def _submit(args: argparse.Namespace) -> None:
    from . import kaggle_job

    name = load_config(args.config).name
    job_id = kaggle_job.write_job(
        args.folder, args.owner, name, args.source, args.commit, args.config.stem
    )
    if not args.dry_run:
        kaggle_job.submit(args.folder)
    print(job_id)


def _wait(args: argparse.Namespace) -> None:
    from . import kaggle_job

    done = kaggle_job.wait(args.job, args.timeout_minutes)
    if args.github_output:
        with args.github_output.open("a") as file:
            file.write(f"done={str(done).lower()}\n")


def _download(args: argparse.Namespace) -> None:
    from . import kaggle_job

    kaggle_job.download(args.job, args.target)


def _publish(args: argparse.Namespace) -> None:
    from .publish import publish

    print(publish(args.artifacts, args.repo, args.private))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tinyasr-bn", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    run = commands.add_parser("run", help="run the whole pipeline on this machine's GPUs")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--workspace", type=Path, default=Path("work"))
    run.add_argument("--artifacts", type=Path, default=Path("dist"))
    run.add_argument("--source", default="local", help="repository URL recorded in the results")
    run.add_argument("--commit", default="uncommitted", help="commit recorded in the results")
    run.set_defaults(handler=_run)

    submit = commands.add_parser("submit", help="start a run on Kaggle")
    submit.add_argument("--config", type=Path, required=True)
    submit.add_argument("--owner", required=True, help="Kaggle user name")
    submit.add_argument("--source", required=True, help="public URL Kaggle clones the code from")
    submit.add_argument("--commit", required=True, help="full hash of a pushed commit")
    submit.add_argument("--folder", type=Path, default=Path("build/kaggle"))
    submit.add_argument("--dry-run", action="store_true", help="only write the job files")
    submit.set_defaults(handler=_submit)

    wait = commands.add_parser("wait", help="wait for a Kaggle run to finish")
    wait.add_argument("job", help="<owner>/<run name>")
    wait.add_argument("--timeout-minutes", type=float, default=720)
    wait.add_argument("--github-output", type=Path, help="file that receives done=true|false")
    wait.set_defaults(handler=_wait)

    download = commands.add_parser("download", help="download the output of a Kaggle run")
    download.add_argument("job", help="<owner>/<run name>")
    download.add_argument("target", type=Path)
    download.set_defaults(handler=_download)

    publish = commands.add_parser("publish", help="publish artifacts to the Hugging Face Hub")
    publish.add_argument("artifacts", type=Path)
    publish.add_argument("--repo", required=True, help="<user>/<model name>")
    publish.add_argument("--private", action="store_true")
    publish.set_defaults(handler=_publish)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)
