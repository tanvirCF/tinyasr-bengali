"""Submit a run to Kaggle's GPUs and follow it from outside."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from string import Template

JOB_TEMPLATE = Path(__file__).parent / "templates/kaggle_job.py.txt"
ACCELERATOR = "NvidiaTeslaT4"  # two T4 GPUs
POLL_SECONDS = 120
_STATUS = re.compile(r'status "(?:KernelWorkerStatus\.)?(\w+)"')


class KaggleJobError(RuntimeError):
    """The Kaggle job ended without producing its artifacts."""


def _kaggle(*args: str) -> str:
    result = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if result.returncode:
        raise KaggleJobError(f"kaggle {args[0]} {args[1]}: {result.stdout}{result.stderr}".strip())
    return result.stdout


def write_job(folder: Path, owner: str, name: str, source: str, commit: str, config: str) -> str:
    """Write the script and metadata that ``kaggle kernels push`` uploads; returns the job id."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Expected a full commit hash, not {commit!r}")
    job_id = f"{owner}/{name}"
    metadata = {
        "id": job_id,
        "title": name,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": ACCELERATOR,
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    script = Template(JOB_TEMPLATE.read_text()).substitute(
        source=source, commit=commit, config=config
    )
    (folder / "job.py").write_text(script)
    return job_id


def submit(folder: Path) -> None:
    output = _kaggle("kernels", "push", "--path", str(folder))
    print(output)
    # The CLI reports some failures, such as an exhausted GPU quota, with exit code 0.
    if "successfully pushed" not in output:
        raise KaggleJobError(output.strip())


def parse_status(output: str) -> str:
    match = _STATUS.search(output)
    if not match:
        raise KaggleJobError(f"Unexpected status output: {output.strip()}")
    return match.group(1).lower()


def wait(job_id: str, timeout_minutes: float) -> bool:
    """Return True when the job has completed, False when it is still running at the deadline."""
    deadline = time.monotonic() + 60 * timeout_minutes
    while True:
        status = parse_status(_kaggle("kernels", "status", job_id))
        print(f"{time.strftime('%H:%M')} {job_id}: {status}", flush=True)
        if status == "complete":
            return True
        if status not in {"queued", "running"}:
            print(_kaggle("kernels", "logs", job_id)[-8000:])
            raise KaggleJobError(f"{job_id} ended with status {status}")
        if time.monotonic() + POLL_SECONDS > deadline:
            return False
        time.sleep(POLL_SECONDS)


def download(job_id: str, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    _kaggle("kernels", "output", job_id, "--path", str(target), "--page-size", "200", "--force")
