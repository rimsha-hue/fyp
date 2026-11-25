"""Load demo_app/config/*.yaml."""
from functools import lru_cache

import yaml

from demo_app.backend import DEMO, REPO


@lru_cache(maxsize=None)
def demo_config() -> dict:
    return yaml.safe_load((DEMO / "config/demo.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def reps_config() -> dict:
    return yaml.safe_load((DEMO / "config/reps.yaml").read_text(encoding="utf-8"))


def repo_path(p: str):
    return REPO / p
