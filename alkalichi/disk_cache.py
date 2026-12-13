"""Disk cache of built tables: pickles in CACHE_ENV's directory, keyed on the inputs and on alkalichi's code.

A pickle runs code when it is loaded: the directory must be writable by its owner alone
(store creates it with mode 0o700).
"""

import contextlib
import functools
import hashlib
import os
import pathlib
import pickle
import re
import stat
import tempfile
import warnings

import jax
import numpy as np

from alkalichi import native

CACHE_ENV = "ALKALICHI_CACHE_DIR"  # environment variable naming the cache directory; set but empty switches the disk cache off
CACHE_DEFAULT = "~/.cache/alkalichi/tables"  # the directory when CACHE_ENV is unset
CACHE_MAX_BYTES = (
    8 * 2**30
)  # bytes kept in the directory, least recently used evicted first: ten two-beam tables of the radial fit (797 MB pickled at 32 nodes per decade, measured 2026-12-12)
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
PICKLE_PROTOCOL = 5  # arrays reach the file without an intermediate copy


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
    """SHA-256 of what computes a table: alkalichi's Python sources, its native CPU library, the jax and numpy versions."""
    digest = hashlib.sha256(f"{jax.__version__} {np.__version__}".encode())
    sources = sorted(pathlib.Path(__file__).parent.glob("*.py"))
    library = native._library_path(native.LIBRARY)
    for path in sources if library is None else [*sources, library]:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def key(prefix: str, *inputs: object) -> str:
    """File stem of the value the current code computes from inputs: prefix, then a SHA-256 of repr(inputs) and code_digest()."""
    text = repr(inputs) + code_digest()
    return f"{prefix}-{hashlib.sha256(text.encode()).hexdigest()}"


def load(stem: str) -> object | None:
    """The value stored under stem, marked as just used; None when absent, unreadable (with a warning) or the cache is off."""
    root = directory()
    if root is None:
        return None
    path = root / (stem + CACHE_SUFFIX)
    try:
        with path.open("rb") as file:
            value = pickle.load(file)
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


def store(stem: str, value: object) -> None:
    """Write value under stem (temporary file, then an atomic rename) and evict down to CACHE_MAX_BYTES; a failed write only warns."""
    root = directory()
    if root is None:
        return
    temporary = None
    try:
        root.mkdir(mode=DIRECTORY_MODE, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=root, prefix=stem, suffix=TEMPORARY_SUFFIX, delete=False
        ) as file:
            temporary = pathlib.Path(file.name)
            pickle.dump(value, file, protocol=PICKLE_PROTOCOL)
        final = root / (stem + CACHE_SUFFIX)
        os.replace(temporary, final)
        _evict(root, final)
    except OSError as error:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        warnings.warn(f"table cache {root} not written: {error}", UserWarning)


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
