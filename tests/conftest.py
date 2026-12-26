"""All tests write into pytest's own temporary library."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from neuralab.config import default_config, mlp
from neuralab.engine import runtime as rt
from neuralab.engine.training import Session
from neuralab.store import Store


@pytest.fixture(autouse=True, scope="session")
def configure():
    rt.setup()


@pytest.fixture
def store(tmp_path):
    db = Store(tmp_path / "lab")
    yield db
    db.close()


@pytest.fixture
def cfg():
    config = default_config()
    config["data"].update(n=100, seed=19)
    config["train"].update(seed=42, device="cpu", batch=14, steps=8, validate_every=3, interval=10)
    config["model"] = mlp((8, 8))
    config["probe"].update(epsilon=0.2, directions=3)
    return config


@pytest.fixture
def session(store, cfg):
    s = Session.create(store, cfg)
    s.train_steps(8)
    return s
