"""Initialization shares a single HDF5 context."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import h5py
import pytest

from yoki5.base import Store


def test_initialize_opens_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = Store.open
    calls = []

    @contextmanager
    def tracked(self: Store, mode: str | None = None) -> Iterator[h5py.File]:
        calls.append(mode)
        with original(self, mode) as h5:
            yield h5

    monkeypatch.setattr(Store, "open", tracked)
    store = Store(tmp_path / "groups.h5", groups=["one", "two"], attributes={"VERSION": "1.0"})
    assert len(calls) == 1
    assert store.HDF5_GROUPS == ["one", "two"]
    assert store.HDF5_ATTRIBUTES["VERSION"] == "1.0"
    calls.clear()
    reopened = Store(store.path, mode="r")
    assert len(calls) == 0  # read-only stores read the header lazily
    assert reopened.HDF5_GROUPS == store.HDF5_GROUPS
    assert reopened.VERSION == "1.0"
    assert reopened.HDF5_ATTRIBUTES["VERSION"] == "1.0"
    assert calls == ["r"]


def test_read_only_init_does_not_touch_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "store.h5"
    Store(path, groups=["one"], attributes={"VERSION": "2.0"})

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("filesystem accessed during read-only init")

    with monkeypatch.context() as m:
        m.setattr(h5py, "File", fail)
        m.setattr(Path, "exists", fail)
        store = Store(path, mode="r")
    assert store.VERSION == "2.0"
    assert store.HDF5_GROUPS == ["one"]


def test_read_only_missing_file_has_na_version(tmp_path: Path) -> None:
    store = Store(tmp_path / "missing.h5", mode="r")
    assert store.VERSION == "N/A"
    assert store.HDF5_GROUPS == []
    assert store.HDF5_ATTRIBUTES == {}
    assert not (tmp_path / "missing.h5").exists()


def test_read_only_header_is_not_lazy_when_class_pins_it(tmp_path: Path) -> None:
    class PinnedStore(Store):
        VERSION = "class"

    path = tmp_path / "store.h5"
    Store(path, attributes={"VERSION": "file"})
    assert PinnedStore(path, mode="r").VERSION == "file"


def test_no_header_without_init(tmp_path: Path) -> None:
    path = tmp_path / "store.h5"
    Store(path)
    store = Store(path, mode="r", init=False)
    with pytest.raises(AttributeError):
        _ = store.VERSION
    with pytest.raises(AttributeError):
        _ = store.not_an_attribute


def test_attribute_error_inside_property_keeps_its_message(tmp_path):
    """The lazy-header `__getattr__` must not replace an AttributeError raised inside a subclass property."""

    class _Store(Store):
        @property
        def broken(self):
            return self.missing_thing.value

    store = _Store(tmp_path / "missing.h5", mode="r")
    with pytest.raises(AttributeError, match="missing_thing"):
        _ = store.broken
