"""NaN-propagating aggregation and strict binary-record helpers for numerical oracle scripts."""
import math
import os


def worst_of(current, value):
    """Return max(current, value), propagating NaN instead of silently dropping it."""
    a, b = float(current), float(value)
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return a if a >= b else b


def nan_first_key(item):
    """Sort key (for reverse=True) that places NaN entries ahead of finite values."""
    val = float(item[0])
    return (math.isnan(val), 0.0 if math.isnan(val) else val, item[1])


def read_f64_bin(path, np_mod=None):
    """Read a float64 binary record, failing loudly if byte size is not a multiple of 8."""
    if np_mod is None:
        import numpy as np_mod
    itemsize = 8
    nbytes = os.path.getsize(path)
    if nbytes % itemsize != 0:
        raise ValueError(
            f"{path}: trailing/truncated bytes ({nbytes} B is not a multiple of {itemsize} B for float64)"
        )
    arr = np_mod.fromfile(path, dtype=np_mod.float64)
    expected = nbytes // itemsize
    if len(arr) != expected:
        raise ValueError(
            f"{path}: short read ({len(arr)} float64 elements from {nbytes} B, expected {expected})"
        )
    return arr
