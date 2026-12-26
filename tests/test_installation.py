"""Source and wheel installs must select writable, deliberately separate libraries."""

import os
import tomllib

from neuralab import __version__, config


def test_source_default_and_explicit_override(tmp_path, monkeypatch):
    monkeypatch.delenv("NEURALAB_HOME", raising=False)
    assert config.lab_root() == config.ROOT / "labdata"
    assert config.guide_path().is_file()
    assert "神经" in config.guide_path().read_text("utf8")
    monkeypatch.setenv("NEURALAB_HOME", str(tmp_path / "另一个 库"))
    assert config.lab_root() == tmp_path / "另一个 库"


def test_installed_package_uses_user_data_and_includes_guide(tmp_path, monkeypatch):
    package = tmp_path / "site-packages"
    local = tmp_path / "user"
    monkeypatch.setenv("LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME", str(local))
    assert config._writable_root(package) == local / "NeuraLab"
    assert not local.exists()
    guide = package / "share" / "neuralab" / "工作台指南.md"
    guide.parent.mkdir(parents=True)
    guide.write_text("test", encoding="utf8")
    monkeypatch.setattr(config, "ROOT", package)
    assert config.guide_path() == guide


def test_package_version_has_one_source():
    project = tomllib.loads((config.ROOT / "pyproject.toml").read_text("utf8"))
    assert project["tool"]["setuptools"]["dynamic"]["version"]["attr"] == "neuralab.__version__"
    assert "version" in project["project"]["dynamic"]
    assert all(segment.isdigit() for segment in __version__.split("."))
