"""disk_cache: round trip, the off switch, least-recently-used eviction, unreadable entries, failed writes."""

import os
import pathlib
import pickle
import warnings
from unittest.mock import Mock

import numpy as np
import pytest
from alkalichi import disk_cache, native

PAYLOAD_BYTES = 1000  # bytes; an entry of the eviction test
FOREIGN_BYTES = 10_000  # bytes; a file the cache did not write
TRUNCATED_BYTES = 20  # bytes kept of a pickle to make it unreadable
EVICTION_ENTRIES = 2.5  # entries the capped directory of the eviction test holds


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
    monkeypatch.setattr(pickle, "dump", Mock(side_effect=OSError("disk full")))
    with pytest.warns(UserWarning, match="not written"):
        disk_cache.store(_stem(0), 1)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("changed", ["module.py", "library.so"])
def test_code_digest_follows_the_sources_and_the_library(
    changed, tmp_path, monkeypatch
):
    """Rewriting a Python source or the native library changes code_digest."""
    for name in ("module.py", "library.so"):
        (tmp_path / name).write_bytes(b"before")
    monkeypatch.setattr(disk_cache, "__file__", str(tmp_path / "disk_cache.py"))
    monkeypatch.setattr(native, "_library_path", lambda _: tmp_path / "library.so")
    digest = disk_cache.code_digest.__wrapped__()
    assert disk_cache.code_digest.__wrapped__() == digest
    (tmp_path / changed).write_bytes(b"after")
    assert disk_cache.code_digest.__wrapped__() != digest
