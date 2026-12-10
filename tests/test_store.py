"""Test store class."""

import os

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from yoki5._pandas import HAS_PANDAS
from yoki5.base import Store
from yoki5.repack import repack, repack_and_replace


def test_store_init(tmp_path):
    path = tmp_path / "test.h5"
    store = Store(path)
    assert store.path == str(path), "Path should be the same"
    assert store.store_name == "test", "Store name should be test"
    assert store.unique_id, "Unique id should be None"
    assert store.can_write(), "Should not be able to write"
    store.check_can_write()

    store = Store(path, mode="r")
    assert not store.can_write(), "Should not be able to write"
    with pytest.raises(OSError):
        store.check_can_write()
    with store.enable_write():
        assert store.can_write(), "Should be able to write"


def test_store_attrs(tmp_path):
    path = tmp_path / "test.h5"
    store = Store(path, groups=["group1", "group2", "group3"], attributes={"attr1": 1, "attr2": "two"})
    # check attrs
    assert store.attrs["attr1"] == 1
    assert store.attrs["attr2"] == "two"
    store.attrs["attr3"] = "three"
    assert store.attrs["attr3"] == "three"
    assert store.attrs.get("attr4") is None
    assert store.attrs.get("attr4", "test") == "test"
    assert "attr3" in store.attrs
    assert "attr4" not in store.attrs
    assert store.has_attr("attr3")
    assert not store.has_attr("attr4")
    assert store.has_attr("attr1", "attr1")
    assert not store.has_attr("attr1", "attr4")

    # parser
    attrs = store.attrs.to_dict()
    assert isinstance(attrs, dict)
    assert "attr1" in attrs
    assert "attr2" in attrs
    assert "attr3" in attrs

    store = Store(path, mode="r")
    assert "attr3" in store.attrs
    with pytest.raises(OSError):
        store.attrs["attr4"] = "test"


def test_store_attrs_read_does_not_modify_file(tmp_path):
    path = tmp_path / "test.h5"
    store = Store(path, attributes={"attr1": 1})
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns - 10_000_000_000))
    mtime = os.stat(path).st_mtime_ns
    assert store.attrs["attr1"] == 1
    assert "attr1" in store.attrs
    assert store.attrs.get("missing", 5) == 5
    assert store.attrs.to_dict()["attr1"] == 1
    assert os.stat(path).st_mtime_ns == mtime
    store.attrs["attr2"] = 2  # writes still go through the store's own mode
    assert store.attrs["attr2"] == 2
    assert os.stat(path).st_mtime_ns != mtime


def test_store_attrs_read_while_open_for_writing(tmp_path):
    store = Store(tmp_path / "test.h5", attributes={"attr1": 1})
    with store.open() as h5:
        h5.attrs["attr2"] = 2
        assert store.attrs["attr2"] == 2
        assert store.attrs.to_dict()["attr1"] == 1
        h5.attrs["attr3"] = 3
    assert store.attrs["attr3"] == 3


def test_store_attrs_missing_file(tmp_path):
    # a writable store still creates a missing file on an attribute read, as when it opened with its own mode
    path = tmp_path / "test.h5"
    store = Store(path, init=False)
    assert store.attrs.get("attr1") is None
    assert path.exists()
    # a read-only store raises
    store = Store(tmp_path / "other.h5", mode="r", init=False)
    with pytest.raises(FileNotFoundError):
        store.attrs.get("attr1")


def test_store_api(tmp_path):
    path = tmp_path / "test.h5"
    store = Store(path, groups=["group1", "group2", "group3"])

    # check groups
    assert "group1" in store
    group_names = store.get_group_names()
    assert len(group_names) == 3
    assert "group1" in group_names
    assert "group2" in group_names
    assert store.has_group("group1", "group2", "group3")
    assert not store.has_group("group4")

    assert not store.check_missing("group1")
    assert store.check_missing("group5")

    # add data
    store.add_data_to_group("group1", {"data": [1, 2, 3]}, attributes={"attr": "value"})
    store.add_data_to_group("group2", {"data": [1, 2, 3]}, attributes={"attr": "value"})
    data, attrs = store.get_group_data_and_attrs("group1")
    assert "data" in data
    assert "attr" in attrs
    attrs = store.get_group_attrs("group1")
    assert "attr" in attrs
    data, _, _ = store.get_group_data("group1")
    assert "data" in data
    _, group_names = store.get_names_for_group("group1")
    assert "data" in group_names
    assert len(group_names) == 1
    array = store.get_array("group1", "data")
    assert isinstance(array, np.ndarray)
    arrays = store.get_arrays("group1", "data")
    assert isinstance(arrays, list)
    assert len(arrays) == 1
    # rename array
    assert not store.has_array("group1", "data2")
    store.rename_array("data", "data2", "group1")
    assert not store.has_array("group1", "data")
    assert store.has_array("group1", "data2")
    # remove array
    store.remove_array("group1", "data2")
    assert not store.has_array("group1", "data2")
    # attributes
    store.add_attribute(attr6=2, attr7=1)
    assert store.has_attr("attr6")
    assert store.has_attr("attr7")
    store.add_attributes_to_group("group1", attr8=1, attr9=2)
    assert store.has_attr("attr8", group="group1")
    assert store.has_attr("attr9", group="group1")

    # reset group
    assert store.has_any_data("group2")
    store.reset_group("group2")
    assert not store.has_any_data("group2")


def test_store_write_methods_respect_mode(tmp_path):
    path = tmp_path / "test.h5"
    Store(path, groups=["group1"])
    store_read = Store(path, mode="r")

    with pytest.raises(OSError):
        store_read.set_attr("group1", "attr", "value")

    with pytest.raises(OSError):
        store_read.add_attribute(attr=1)

    with pytest.raises(OSError):
        store_read.add_attributes_to_group("group1", attr=1)

    with pytest.raises(OSError):
        store_read.add_data_to_group("group1", {"data": [1, 2, 3]})


def test_enable_write_restores_mode_after_error(tmp_path):
    store = Store(tmp_path / "test.h5", mode="r")

    with pytest.raises(RuntimeError), store.enable_write():
        assert store.mode == "a"
        raise RuntimeError("boom")

    assert store.mode == "r"


@pytest.mark.skipif(not HAS_PANDAS, reason="Pandas not installed")
def test_store_api_dataframe(tmp_path):
    import pandas as pd

    path = tmp_path / "test.h5"
    store = Store(path, groups=["group1", "group2", "group3"])

    # add/get df
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    store.add_df("group2", df)
    df = store.get_df("group2")
    _, group_names = store.get_names_for_group("group2")
    assert "table" in group_names
    assert len(group_names) == 1
    assert isinstance(df, pd.DataFrame)


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_store_sparse(tmp_path, fmt):
    path = tmp_path / "test.h5"
    store = Store(path, groups=["group1"])

    # add/get sparse array
    matrix = csr_matrix(np.eye(3)).asformat(fmt)
    store.add_data_to_group("group1", matrix, as_sparse=True)
    # ensure correct attributes have been set
    assert store.has_attr("format", group="group1")
    assert store.has_attr("format", group="group1")

    matrix2 = store.get_sparse_array("group1")
    assert matrix2.shape == matrix.shape
    assert np.allclose(matrix2.toarray(), matrix.toarray())
    assert matrix.format == matrix2.format


def test_repack(tmp_path):
    path_from = tmp_path / "test.h5"
    store = Store(path_from, groups=["group1"])
    store.add_data_to_group("group1", {"data": [1, 2, 3]}, attributes={"attr": "value"})

    # repack
    path_to = tmp_path / "test2.h5"
    repack(path_from, path_to)
    store2 = Store(path_to)
    assert store2.has_any_data("group1")
    data, attrs = store2.get_group_data_and_attrs("group1")
    assert "data" in data
    assert "attr" in attrs


def test_repack_and_replace(tmp_path):
    path_from = tmp_path / "test.h5"
    store = Store(path_from, groups=["group1"])
    store.add_data_to_group("group1", {"data": [1, 2, 3]}, attributes={"attr": "value"})

    path_to = tmp_path / "tmp.h5"
    repack_and_replace(path_from, path_to)
    assert path_from.exists()
    assert not path_to.exists()


def test_repack_and_replace_no_tmp(tmp_path):
    path_from = tmp_path / "test.h5"
    store = Store(path_from, groups=["group1"])
    store.add_data_to_group("group1", {"data": [1, 2, 3]}, attributes={"attr": "value"})

    repack_and_replace(path_from)
    assert path_from.exists()


def test_repack_rejects_non_file_source(tmp_path):
    with pytest.raises(ValueError, match="must exist"):
        repack(tmp_path / "missing.h5", tmp_path / "copy.h5")

    source_dir = tmp_path / "source_dir"
    source_dir.mkdir()
    with pytest.raises(ValueError, match="must be a file"):
        repack(source_dir, tmp_path / "copy.h5")


def test_store_keep_open_reuses_one_handle(tmp_path, monkeypatch):
    """Inside `keep_open`, every `open` from the same thread reuses the kept handle; nesting is allowed."""
    import h5py

    path = tmp_path / "test.h5"
    store = Store(path, groups=["group1"])
    store.add_data_to_group("group1", {"values": np.arange(4)}, {"attr1": 1})
    store = Store(path, mode="r")

    n_opens = []
    original = h5py.File.__init__

    def _counting_init(self, name, *args, **kwargs):
        if isinstance(name, (str, os.PathLike)):
            n_opens.append(name)
        original(self, name, *args, **kwargs)

    monkeypatch.setattr(h5py.File, "__init__", _counting_init)
    with store.keep_open():
        with store.keep_open():
            assert store.get_attr("group1", "attr1") == 1
        assert store.has_group("group1")
        assert store.get_array("group1", "values").tolist() == [0, 1, 2, 3]
    assert len(n_opens) == 1

    # outside the block every call opens the file again
    assert store.get_attr("group1", "attr1") == 1
    assert len(n_opens) == 2


def test_store_keep_open_is_per_thread_and_read_only_handle_does_not_serve_writes(tmp_path):
    """Other threads open their own handle, and a write request never gets a kept read-only handle."""
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "test.h5"
    Store(path, groups=["group1"]).add_data_to_group("group1", {"values": np.arange(4)})
    store = Store(path, mode="r")

    with store.keep_open(), store.open() as kept:
        with ThreadPoolExecutor(1) as pool:
            other = pool.submit(lambda: store._get_kept_handle("r")).result()
        assert other is None
        assert store._get_kept_handle("r") is kept
        assert store._get_kept_handle("a") is None
        assert store._get_kept_handle("w") is None
    assert not kept.id.valid  # closed when the block ends
