"""Load the project configuration."""

import os
from pathlib import Path

import yaml


def load_config(path: str | Path = "configs/data.yaml"):
    """Read the YAML config into a dictionary.

    The environment variable CHOLECSEG_ROOT, if set, overrides data.root.
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if "data" in cfg and os.environ.get("CHOLECSEG_ROOT"):
        cfg["data"]["root"] = os.environ["CHOLECSEG_ROOT"]
    return cfg