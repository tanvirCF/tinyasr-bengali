from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from tinyasr_bn.checkpoints import average_checkpoints, load_state  # noqa: E402


def save(path: Path, **weights: float) -> Path:
    model = {name: torch.full((2, 2), value) for name, value in weights.items()}
    torch.save({"model": model, "exp_dir": path.parent}, path)
    return path


def test_average_of_trainer_checkpoints(tmp_path):
    paths = [save(tmp_path / "1.pt", w=1.0), save(tmp_path / "2.pt", w=4.0)]
    average_checkpoints(paths, tmp_path / "average.safetensors")
    assert torch.equal(load_state(tmp_path / "average.safetensors")["w"], torch.full((2, 2), 2.5))


def test_diverged_training_is_reported(tmp_path):
    path = save(tmp_path / "1.pt", w=float("nan"))
    with pytest.raises(ValueError, match="diverged"):
        average_checkpoints([path], tmp_path / "average.safetensors")


def test_quantization_aware_weights_are_unwrapped(tmp_path):
    original = {"a.parametrizations.weight.original": torch.ones(2), "a.bias": torch.zeros(2)}
    torch.save({"model": original}, tmp_path / "qat.pt")
    assert load_state(tmp_path / "qat.pt").keys() == {"a.weight", "a.bias"}
