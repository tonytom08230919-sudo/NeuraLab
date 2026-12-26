"""The release check reports locations without echoing matched sensitive values."""

import pytest

from examples.check_release import check_text, permitted


def test_public_paths_are_specific():
    for path in (
        "neuralab/engine/training.py",
        "tests/test_release.py",
        "docs/figures/directions.png",
        "examples/fixtures/residual.safetensors",
    ):
        assert permitted(path)
    for path in (
        "labdata/runs/123/checkpoint.pt",
        "examples/fixtures/private.csv",
        "neuralab/exports/run/analysis.json",
        "docs/credentials.json",
        "scratch/test.py",
        "neuralab/.env",
        "other-project/script.py",
        "tests/__pycache__/module.py",
        "reports/summary.json",
    ):
        assert not permitted(path)


def test_sensitive_value_is_not_echoed():
    marker = "abcde" * 8
    for content in (
        "ghp_" + marker,
        "token = 'sk-" + marker + "'",
        "https://user:" + marker + "@example.invalid",
        "password = '" + marker + "'",
        "C:" + "\\Users\\" + marker + "\\file",
    ):
        with pytest.raises(ValueError, match="test-file at line 2") as exc:
            check_text("test-file", ("header\n" + content).encode())
        assert marker not in str(exc.value)
    check_text("readme", b"Set NEURALAB_HOME to a directory on your workstation.")
