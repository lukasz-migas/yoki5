"""Test atomic export helpers."""

from pathlib import Path

import pytest

from yoki5.export import _atomic_write


def _writer(content: str):
    def _write(path: Path) -> None:
        path.write_text(content)

    return _write


def test_atomic_write_creates_file(tmp_path: Path) -> None:
    path = tmp_path / "file.h5"
    assert _atomic_write(path, _writer("new")) == path
    assert path.read_text() == "new"
    assert not list(tmp_path.glob(".file.h5.*.tmp"))


def test_atomic_write_requires_override_for_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "file.h5"
    path.write_text("old")
    with pytest.raises(FileExistsError):
        _atomic_write(path, _writer("new"))
    assert path.read_text() == "old"


def test_atomic_write_overrides_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "file.h5"
    path.write_text("old")
    _atomic_write(path, _writer("new"), override=True)
    assert path.read_text() == "new"
    assert not list(tmp_path.glob(".file.h5.*.tmp"))


def test_failed_write_preserves_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "file.h5"
    path.write_text("old")

    def _fail(temp_path: Path) -> None:
        temp_path.write_text("partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        _atomic_write(path, _fail, override=True)
    assert path.read_text() == "old"
    assert not list(tmp_path.glob(".file.h5.*.tmp"))


def test_failed_replace_preserves_existing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "file.h5"
    path.write_text("old")

    def _fail_replace(self: Path, target: Path) -> Path:
        raise OSError("network drive error")

    monkeypatch.setattr(Path, "replace", _fail_replace)
    with pytest.raises(OSError, match="network drive error"):
        _atomic_write(path, _writer("new"), override=True)
    assert path.read_text() == "old"
    assert not list(tmp_path.glob(".file.h5.*.tmp"))
