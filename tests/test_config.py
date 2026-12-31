from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from tinyasr_bn.config import load_config

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_configs_are_valid(path):
    config = load_config(path)
    assert config.train.checkpoint_steps()[-1] == config.train.end_step


def test_checkpoint_steps_are_the_last_ones_saved():
    train = load_config(CONFIGS / "finetune.yaml").train
    train = replace(train, start_step=1000, steps=1000, save_every=250, average_last=3)
    assert train.checkpoint_steps() == [1500, 1750, 2000]


def test_unknown_keys_are_rejected(tmp_path):
    raw = yaml.safe_load((CONFIGS / "smoke.yaml").read_text())
    raw["train"]["learning_rate"] = 1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(path)
