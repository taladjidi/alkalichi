"""disk_cache: round trip, the off switch, least-recently-used eviction, unreadable entries, failed writes, mapped arrays."""

import mmap
import os
import pathlib
import pickle
import shutil
import warnings
from typing import NamedTuple
from unittest.mock import Mock

import numpy as np
import pytest
from alkalichi import disk_cache, native

PAYLOAD_BYTES = 1000  # bytes; an entry of the eviction test
FOREIGN_BYTES = 10_000  # bytes; a file the cache did not write
TRUNCATED_BYTES = 20  # bytes kept of a pickle to make it unreadable
EVICTION_ENTRIES = 2.5  # entries the capped directory of the eviction test holds
ARRAY_LENGTH = 5000  # elements; an array of more than one page in every dtype but bool
SCRATCH_TEST_BYTES = 1024  # bytes; SCRATCH_MIN_BYTES of the scratch tests


class _Arrays(NamedTuple):
    """Arrays of the kinds a table holds."""

    single: np.ndarray
    double: np.ndarray
    compound: np.ndarray
    flags: np.ndarray
    none: np.ndarray
    strided: np.ndarray


def _stem(n):
    """A real cache stem, as disk_cache.key makes."""
    return disk_cache.key("test", n)


def test_store_then_load_round_trips(tmp_path, monkeypatch):
    """What is stored is loaded back, in one file."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    disk_cache.store(_stem(0), {"x": np.arange(3)})
    assert np.array_equal(disk_cache.load(_stem(0))["x"], np.arange(3))
    assert [p.name for p in tmp_path.iterdir()] == [_stem(0) + ".pkl"]


def test_empty_variable_switches_the_cache_off(tmp_path, monkeypatch):
    """An empty CACHE_ENV stores and loads nothing."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, "")
    assert disk_cache.directory() is None
    disk_cache.store(_stem(0), 1)
    assert disk_cache.load(_stem(0)) is None
    assert not list(tmp_path.iterdir())


def test_directory_writable_by_others_switches_the_cache_off(tmp_path, monkeypatch):
    """A directory others can write is not trusted: nothing is stored or loaded."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    tmp_path.chmod(0o777)
    with pytest.warns(UserWarning, match="writable by others"):
        disk_cache.store(_stem(0), 1)
        assert disk_cache.load(_stem(0)) is None
    assert not list(tmp_path.glob("*.pkl"))


def test_directory_of_another_user_switches_the_cache_off(tmp_path, monkeypatch):
    """A directory owned by another user is not trusted."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    other = os.getuid() + 1
    monkeypatch.setattr(os, "getuid", lambda: other)
    with pytest.warns(UserWarning, match="not owned"):
        assert disk_cache.directory() is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores the mode bits")
def test_unsearchable_parent_switches_the_cache_off(tmp_path, monkeypatch):
    """A cache directory that cannot be examined is not trusted."""
    locked = tmp_path / "locked"
    locked.mkdir()
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(locked / "tables"))
    locked.chmod(0o000)
    try:
        with pytest.warns(UserWarning):
            assert disk_cache.directory() is None
    finally:
        locked.chmod(0o700)


def test_no_home_switches_the_cache_off(monkeypatch):
    """Without a home directory to expand, the cache is off."""
    monkeypatch.delenv(disk_cache.CACHE_ENV, raising=False)

    def no_home(self):
        raise RuntimeError("no home")

    monkeypatch.setattr(pathlib.Path, "expanduser", no_home)
    with pytest.warns(UserWarning, match="no home directory"):
        assert disk_cache.directory() is None


def test_least_recently_used_entry_is_evicted(tmp_path, monkeypatch):
    """Past the size cap the entry unused longest goes, a loaded one and foreign files stay."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    payload = bytes(PAYLOAD_BYTES)
    a, b, c = (tmp_path / (_stem(n) + ".pkl") for n in range(3))
    disk_cache.store(_stem(0), payload)
    disk_cache.store(_stem(1), payload)
    os.utime(a, (1, 1))
    os.utime(b, (2, 2))
    notes = tmp_path / "notes.txt"
    notes.write_bytes(bytes(FOREIGN_BYTES))
    os.utime(notes, (0, 0))
    monkeypatch.setattr(
        disk_cache, "CACHE_MAX_BYTES", int(EVICTION_ENTRIES * a.stat().st_size)
    )
    disk_cache.load(_stem(0))
    disk_cache.store(_stem(2), payload)
    assert not b.exists()
    assert a.exists()
    assert c.exists()
    assert notes.exists()


def test_unreadable_entry_warns_and_misses(tmp_path, monkeypatch):
    """A truncated entry warns and is a miss."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    (tmp_path / (_stem(0) + ".pkl")).write_bytes(
        pickle.dumps(list(range(100)))[:TRUNCATED_BYTES]
    )
    with pytest.warns(UserWarning, match="unreadable"):
        assert disk_cache.load(_stem(0)) is None


def test_entry_that_cannot_be_touched_is_still_a_hit(tmp_path, monkeypatch):
    """A read-only cache serves its entries without a warning."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    disk_cache.store(_stem(0), "value")
    monkeypatch.setattr(os, "utime", Mock(side_effect=PermissionError("read-only")))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert disk_cache.load(_stem(0)) == "value"


def test_failed_write_warns_and_leaves_no_file(tmp_path, monkeypatch):
    """A write that fails warns and removes its temporary file."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("disk full")))
    with pytest.warns(UserWarning, match="not written"):
        disk_cache.store(_stem(0), 1)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("changed", ["module.py", "library.so", "data/kernel.npz"])
def test_code_digest_follows_the_sources_the_library_and_the_data(
    changed, tmp_path, monkeypatch
):
    """Rewriting a Python source, the native library or a packaged data file changes code_digest."""
    (tmp_path / "data").mkdir()
    for name in ("module.py", "library.so", "data/kernel.npz"):
        (tmp_path / name).write_bytes(b"before")
    monkeypatch.setattr(disk_cache, "__file__", str(tmp_path / "disk_cache.py"))
    monkeypatch.setattr(native, "_library_path", lambda _: tmp_path / "library.so")
    digest = disk_cache.code_digest.__wrapped__()
    assert disk_cache.code_digest.__wrapped__() == digest
    (tmp_path / changed).write_bytes(b"after")
    assert disk_cache.code_digest.__wrapped__() != digest


def _owner(array):
    """The object at the end of array's base chain."""
    while isinstance(array, np.ndarray) and array.base is not None:
        array = array.base
    return array


def test_arrays_round_trip_and_are_mapped(tmp_path, monkeypatch):
    """Every kind of array comes back exactly; the contiguous ones are read-only maps."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    ramp = np.arange(ARRAY_LENGTH)
    value = _Arrays(
        single=ramp.astype(np.float32),
        double=ramp.astype(np.float64).reshape(-1, 10),
        compound=np.asfortranarray((ramp * 1j).reshape(-1, 10)),
        flags=ramp % 2 == 0,
        none=np.empty((0, 3)),
        strided=ramp[::3],
    )
    stored = disk_cache.store(_stem(0), value)
    for loaded in (stored, disk_cache.load(_stem(0))):
        assert isinstance(loaded, _Arrays)
        for got, expected in zip(loaded, value, strict=True):
            assert got.dtype == expected.dtype
            np.testing.assert_array_equal(got, expected, strict=True)
        for got in (loaded.single, loaded.double, loaded.compound, loaded.flags):
            assert not got.flags.writeable
            assert isinstance(_owner(got), (mmap.mmap, memoryview))


def test_entry_truncated_in_its_last_buffer_warns_and_misses(tmp_path, monkeypatch):
    """A file that ends inside its last buffer is unreadable."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    disk_cache.store(_stem(0), np.arange(ARRAY_LENGTH))
    path = tmp_path / (_stem(0) + ".pkl")
    os.truncate(path, path.stat().st_size - 1)
    with pytest.warns(UserWarning, match="unreadable"):
        assert disk_cache.load(_stem(0)) is None


def test_store_returns_the_value_when_the_cache_is_off(monkeypatch):
    """With the cache off store hands the value back."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, "")
    value = np.arange(3)
    assert disk_cache.store(_stem(0), value) is value


def test_store_returns_the_value_when_the_write_fails(tmp_path, monkeypatch):
    """A failed write hands the value back."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("disk full")))
    value = np.arange(3)
    with pytest.warns(UserWarning, match="not written"):
        assert disk_cache.store(_stem(0), value) is value


def test_large_empty_array_is_file_backed_and_leaves_no_name(tmp_path, monkeypatch):
    """Above SCRATCH_MIN_BYTES empty maps an unlinked file."""
    root = tmp_path / "tables"
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(root))
    monkeypatch.setattr(disk_cache, "SCRATCH_MIN_BYTES", SCRATCH_TEST_BYTES)
    array = disk_cache.empty((ARRAY_LENGTH, 2), np.float32)
    assert type(array) is np.ndarray
    assert isinstance(array.base, np.memmap)
    assert array.shape == (ARRAY_LENGTH, 2)
    assert array.dtype == np.float32
    array[...] = 1
    assert array.sum() == array.size
    assert not list(root.iterdir())


@pytest.mark.parametrize("why", ["off", "full", "small"])
def test_empty_array_stays_in_memory(why, tmp_path, monkeypatch):
    """With the cache off, too little free space or a small array, empty is np.empty.

    Only too little free space warns.
    """
    monkeypatch.setenv(disk_cache.CACHE_ENV, "" if why == "off" else str(tmp_path))
    if why != "small":
        monkeypatch.setattr(disk_cache, "SCRATCH_MIN_BYTES", SCRATCH_TEST_BYTES)
    if why == "full":
        monkeypatch.setattr(shutil, "disk_usage", Mock(return_value=Mock(free=0)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        array = disk_cache.empty((ARRAY_LENGTH,), np.float64)
    messages = [str(w.message) for w in caught if w.category is UserWarning]
    assert len(messages) == (why == "full")
    assert all("GB array stays in memory" in m and str(tmp_path) in m for m in messages)
    assert array.base is None
    assert array.flags.writeable
    assert array.shape == (ARRAY_LENGTH,)
