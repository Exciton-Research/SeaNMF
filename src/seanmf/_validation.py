"""Shared parameter validation for the public API and the numerical solvers."""

from numbers import Real

import numpy as np


def positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def nonnegative_float(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite, nonnegative number")
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, nonnegative number")
    return float(value)


def seed(value: int | None) -> int | None:
    if value is None:
        return None
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not 0 <= value <= 2**32 - 1
    ):
        raise ValueError("random_state must be None or an integer between 0 and 4294967295")
    return int(value)


def matrix(value, name: str, shape: tuple[int, int] | None = None) -> np.ndarray:
    try:
        result = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric matrix") from exc
    if result.ndim != 2 or 0 in result.shape:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError(f"{name} must contain finite, nonnegative values")
    return result
