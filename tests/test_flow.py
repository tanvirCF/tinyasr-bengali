import json
from dataclasses import asdict
from pathlib import Path

import pytest

from tinyasr_bn import kaggle_job
from tinyasr_bn.config import load_config
from tinyasr_bn.publish import NotAnImprovementError, check_improvement

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def metrics(base: float, tuned: float) -> dict:
    def scores(wer):
        return {c: {"wer": wer, "cer": wer / 3, "clips": 10} for c in ("fleurs", "common_voice")}

    return {
        "base_float32": scores(base),
        "base_int4": scores(base),
        "finetuned_float32": scores(tuned),
        "finetuned_int4": scores(tuned),
    }


def test_job_folder_is_complete_and_the_script_compiles(tmp_path):
    source = "https://github.com/o/r"
    job = kaggle_job.write_job(tmp_path, "me", "run-1", source, COMMIT, "smoke")
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text())
    script = (tmp_path / metadata["code_file"]).read_text()
    compile(script, "job.py", "exec")
    assert job == metadata["id"] == "me/run-1"
    assert metadata["is_private"]
    assert COMMIT in script and "configs/smoke.yaml" in script


def test_job_needs_an_exact_commit(tmp_path):
    with pytest.raises(ValueError, match="commit"):
        kaggle_job.write_job(tmp_path, "me", "run", "https://github.com/o/r", "main", "smoke")


@pytest.mark.parametrize(
    ("output", "status"),
    [
        ('me/run has status "KernelWorkerStatus.RUNNING"', "running"),
        ('me/run has status "complete"', "complete"),
    ],
)
def test_parse_status(output, status):
    assert kaggle_job.parse_status(output) == status


def test_wait_reports_a_failed_job(monkeypatch):
    monkeypatch.setattr(kaggle_job, "_kaggle", lambda *a: 'x has status "error"')
    with pytest.raises(kaggle_job.KaggleJobError, match="error"):
        kaggle_job.wait("me/run", 1)


def test_only_an_improvement_is_published():
    assert check_improvement(metrics(12, 9)) == (12, 9)
    with pytest.raises(NotAnImprovementError):
        check_improvement(metrics(12, 12))


def test_model_card_is_filled_in():
    pytest.importorskip("torch")
    from tinyasr_bn.package import render_model_card

    config = load_config(Path(__file__).parents[1] / "configs/finetune.yaml")
    hours = {c: {"train": 10.0, "dev": 1.0, "test": 1.0} for c in ("fleurs", "common_voice")}
    run = {
        "source": "https://github.com/o/r",
        "commit": COMMIT,
        "config": asdict(config),
        "hours": hours,
        "metrics": metrics(12, 9),
    }
    card = render_model_card(run)
    assert card.startswith("---\nlicense: apache-2.0")
    assert "| **This model, INT4** | 9.00 / 3.00 | 9.00 / 3.00 |" in card
    assert "$" not in card
