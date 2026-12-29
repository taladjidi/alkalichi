"""Disk cache of built tables: pickles in CACHE_ENV's directory, keyed on the inputs and on alkalichi's code.

An entry is one file: the byte length of its index (INDEX_LENGTH_BYTES, little-endian),
the index (the pickle of the value's pickle and of the (offset, size) of each array
buffer), then the buffers, each at a multiple of BUFFER_ALIGNMENT from the start of the
file and offsets counted from the first. load maps the file, so arrays are read-only and
paged in on first use; empty makes a file-backed array for a table under construction.

A pickle runs code when it is loaded: the directory must be writable by its owner alone
(store creates it with mode 0o700).
"""

import contextlib
import functools
import hashlib
import math
import mmap
import os
import pathlib
import pickle
import re
import shutil
import stat
import tempfile
import warnings
from typing import IO

import jax
import numpy as np
import numpy.typing as npt

from alkalichi import native

CACHE_ENV = "ALKALICHI_CACHE_DIR"  # environment variable naming the cache directory; set but empty switches the disk cache off
CACHE_DEFAULT = "~/.cache/alkalichi/tables"  # the directory when CACHE_ENV is unset
CACHE_MAX_BYTES = (
    16 * 2**30
)  # bytes kept in the directory, least recently used evicted first: one two-beam table with trapping of 1813 classes (4.0 GB, and its change with the rates 4.8 GB; from the array shapes, 2026-12-28) and as much again
CACHE_SUFFIX = ".pkl"  # of a stored value
TEMPORARY_SUFFIX = (
    ".tmp"  # of a write in progress, renamed to CACHE_SUFFIX when complete
)
ENTRY_NAME = re.compile(
    r".+-[0-9a-f]{64}.*(\.pkl|\.tmp)"
)  # a stored value or a write in progress: key()'s stem, then CACHE_SUFFIX or a random part and TEMPORARY_SUFFIX
DIRECTORY_MODE = 0o700  # owner only: a pickle runs code when it is loaded
SHARED_WRITE = (
    stat.S_IWGRP | stat.S_IWOTH
)  # mode bits that let others than the owner write the cache directory
PICKLE_PROTOCOL = (
    5  # contiguous arrays are pickled out of band: written and mapped without a copy
)
INDEX_LENGTH_BYTES = 8  # bytes of an entry's first field, the length of its index
BUFFER_ALIGNMENT = 2**14  # bytes; the page of Apple silicon, a multiple of Linux's 4096
BYTES_PER_GB = 1e9  # bytes; the SI gigabyte of the messages
SCRATCH_MIN_BYTES = 2**28  # bytes; a smaller array of empty() stays in memory
SCRATCH_FREE_FACTOR = 3  # free disk space over an array's size for a file-backed one: the scratch, the stored copy and a margin (writing a mapped page on a full disk is SIGBUS)


def _owner_only(path: pathlib.Path) -> bool:
    """Whether the cache directory can be trusted with pickles.

    Args:
        path: The cache directory.

    Returns:
        True when path does not exist, or is owned by this user and writable by no one else;
        False also when the path cannot be examined.
    """
    try:
        info = path.stat()
    except FileNotFoundError:
        return True
    except OSError:
        return False  # unreadable: untrusted, the cache goes off with directory()'s warning
    return info.st_uid == os.getuid() and not info.st_mode & SHARED_WRITE


def directory() -> pathlib.Path | None:
    """The cache directory, or None (disk cache off).

    None when CACHE_ENV is set to the empty string, when no home directory expands
    the path, or when an existing directory is not owned by this user or is writable
    by others (a pickle runs code when loaded).
    """
    value = os.environ.get(CACHE_ENV, CACHE_DEFAULT)
    if not value:
        return None
    try:
        path = pathlib.Path(value).expanduser()
    except RuntimeError:
        warnings.warn(
            "no home directory to expand the table cache path; the disk cache is off",
            UserWarning,
        )
        return None
    if not _owner_only(path):
        warnings.warn(
            f"table cache {path} is not owned by this user or is writable by others (a pickle runs code when loaded); the disk cache is off",
            UserWarning,
        )
        return None
    return path


@functools.cache
def code_digest() -> str:
    """SHA-256 of what computes a table: alkalichi's Python sources, packaged data and native CPU library, the jax and numpy versions."""
    digest = hashlib.sha256(f"{jax.__version__} {np.__version__}".encode())
    package = pathlib.Path(__file__).parent
    sources = [*sorted(package.glob("*.py")), *sorted(package.glob("data/*.npz"))]
    library = native._library_path(native.LIBRARY)
    for path in sources if library is None else [*sources, library]:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def key(prefix: str, *inputs: object) -> str:
    """File stem of the value the current code computes from inputs: prefix, then a SHA-256 of repr(inputs) and code_digest()."""
    text = repr(inputs) + code_digest()
    return f"{prefix}-{hashlib.sha256(text.encode()).hexdigest()}"


def _make_directory(root: pathlib.Path) -> None:
    """Create the cache directory, for its owner alone, unless it exists."""
    root.mkdir(mode=DIRECTORY_MODE, parents=True, exist_ok=True)


def _aligned(position: int) -> int:
    """The first multiple of BUFFER_ALIGNMENT at or after position."""
    return -(-position // BUFFER_ALIGNMENT) * BUFFER_ALIGNMENT


def _write_entry(file: IO[bytes], value: object) -> None:
    """Write value to the empty file in the entry format of the module docstring."""
    buffers: list[pickle.PickleBuffer] = []
    meta = pickle.dumps(value, protocol=PICKLE_PROTOCOL, buffer_callback=buffers.append)
    views = [buffer.raw() for buffer in buffers]
    spans = []
    end = 0
    for view in views:
        offset = _aligned(end)
        spans.append((offset, view.nbytes))
        end = offset + view.nbytes
    index = pickle.dumps((meta, spans), protocol=PICKLE_PROTOCOL)
    file.write(len(index).to_bytes(INDEX_LENGTH_BYTES, "little"))
    file.write(index)
    start = _aligned(file.tell())
    for (offset, _), view in zip(spans, views, strict=True):
        file.write(bytes(start + offset - file.tell()))  # padding
        file.write(view)


def _map_entry(path: pathlib.Path) -> object:
    """The value of the entry at path, its arrays views of the read-only mapped file.

    Raises:
        ValueError: If the file is empty or ends before its last buffer; a foreign or
            corrupt file raises almost anything.
    """
    with path.open("rb") as file:
        view = memoryview(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
    stop = INDEX_LENGTH_BYTES + int.from_bytes(view[:INDEX_LENGTH_BYTES], "little")
    meta, spans = pickle.loads(view[INDEX_LENGTH_BYTES:stop])
    start = _aligned(stop)
    if spans and start + sum(spans[-1]) > len(view):
        raise ValueError("the file ends before its last buffer")
    buffers = [view[start + offset : start + offset + size] for offset, size in spans]
    return pickle.loads(meta, buffers=buffers)


def load(stem: str) -> object | None:
    """The value stored under stem, marked as just used; None when absent, unreadable (with a warning) or the cache is off.

    Its contiguous arrays are read-only and paged in from the file on first use.
    """
    root = directory()
    if root is None:
        return None
    path = root / (stem + CACHE_SUFFIX)
    try:
        value = _map_entry(path)
    except FileNotFoundError:
        return None
    except Exception as error:  # a corrupt pickle raises almost anything
        warnings.warn(
            f"table cache entry {path} is unreadable ({error}); the table is rebuilt",
            UserWarning,
        )
        return None
    with contextlib.suppress(OSError):  # a read-only cache still serves its entries
        os.utime(path)
    return value


def store[T](stem: str, value: T) -> T:
    """Write value under stem (temporary file, then an atomic rename) and evict down to CACHE_MAX_BYTES; a failed write only warns.

    Args:
        stem: The entry's file stem, from key().
        value: A picklable value.

    Returns:
        The stored value as load maps it; value itself when the cache is off, the write
        failed or the entry does not load.
    """
    root = directory()
    if root is None:
        return value
    temporary = None
    try:
        _make_directory(root)
        with tempfile.NamedTemporaryFile(
            dir=root, prefix=stem, suffix=TEMPORARY_SUFFIX, delete=False
        ) as file:
            temporary = pathlib.Path(file.name)
            _write_entry(file, value)
        final = root / (stem + CACHE_SUFFIX)
        os.replace(temporary, final)
        _evict(root, final)
    except OSError as error:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        warnings.warn(f"table cache {root} not written: {error}", UserWarning)
        return value
    loaded = load(stem)
    return loaded if isinstance(loaded, type(value)) else value


def empty(shape: tuple[int, ...], dtype: npt.DTypeLike) -> np.ndarray:
    """An uninitialised writable array for a table under construction.

    Args:
        shape: Its shape.
        dtype: Its dtype.

    Returns:
        An array on an unlinked temporary file in directory(), so its pages can leave
        memory; an array in memory when the cache is off, the array is below
        SCRATCH_MIN_BYTES, the free space is below SCRATCH_FREE_FACTOR times the array,
        or the file cannot be made.

    Warns:
        UserWarning: If the cache is on and an array of at least SCRATCH_MIN_BYTES stays in
            memory.
    """
    size = math.prod(shape) * np.dtype(dtype).itemsize
    root = directory()
    if root is not None and size >= SCRATCH_MIN_BYTES:
        with contextlib.suppress(OSError):
            _make_directory(root)
            if shutil.disk_usage(root).free >= SCRATCH_FREE_FACTOR * size:
                with tempfile.TemporaryFile(dir=root) as file:
                    mapped = np.memmap(file, dtype, "w+", shape=shape)
                return mapped.view(np.ndarray)  # its base keeps the map alive
        warnings.warn(
            f"a {size / BYTES_PER_GB:.3g} GB array stays in memory: no file-backed one "
            f"can be made in {root}",
            UserWarning,
            stacklevel=2,
        )
    return np.empty(shape, dtype)


def _evict(root: pathlib.Path, keep: pathlib.Path) -> None:
    """Delete the least recently used cache files of root (ENTRY_NAME) until the rest hold at most CACHE_MAX_BYTES; keep stays."""
    entries = []
    for path in root.iterdir():
        if not ENTRY_NAME.fullmatch(path.name):
            continue
        try:
            status = path.stat()
        except FileNotFoundError:
            continue  # another process evicted it
        entries.append((status.st_mtime, status.st_size, path))
    total = sum(size for _, size, _ in entries)
    for _, size, path in sorted(entries):
        if total <= CACHE_MAX_BYTES:
            break
        if path != keep:
            path.unlink(missing_ok=True)
            total -= size
