from pathlib import Path

import numpy as np

from surgseg.config import load_config
from surgseg.data.transforms import augment

CONFIG = Path(__file__).parents[1] / "configs" / "data.yaml"


def test_config_has_the_expected_sections():
    cfg = load_config(CONFIG)
    assert set(cfg) >= {"data", "preprocess", "augment"}
    width, height = cfg["preprocess"]["size"]
    assert width > 0 and height > 0


def test_augment_settings_are_valid_parameter_names():
    cfg = load_config(CONFIG)
    image = np.zeros((36, 64, 3), dtype=np.uint8)
    label = np.zeros((36, 64), dtype=np.uint8)
    augment(image, label, 255, **cfg["augment"])   # fails if a name is misspelled


def test_env_variable_overrides_data_root(monkeypatch):
    monkeypatch.setenv("CHOLECSEG_ROOT", "/somewhere/else")
    cfg = load_config(CONFIG)
    assert cfg["data"]["root"] == "/somewhere/else"


def test_env_variable_does_not_break_the_training_config(monkeypatch):
    monkeypatch.setenv("CHOLECSEG_ROOT", "/somewhere/else")
    cfg = load_config(CONFIG.with_name("train.yaml"))     # this file has no "data" section
    assert "data" not in cfg