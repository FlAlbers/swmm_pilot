"""Helpers for releasing memory retained by native simulation libraries."""

from __future__ import annotations

import ctypes
import gc
import os
from functools import lru_cache
from typing import Callable


@lru_cache(maxsize=1)
def _malloc_trim() -> Callable[[int], int] | None:
    """Return glibc malloc_trim when available on this platform."""
    if os.name != "posix":
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim = libc.malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        return trim
    except Exception:
        return None


def release_native_memory_to_os() -> None:
    """Best-effort release of freed Python/native heap memory back to the OS."""
    gc.collect()
    trim = _malloc_trim()
    if trim is None:
        return
    try:
        trim(0)
    except Exception:
        return


__all__ = ["release_native_memory_to_os"]
