# SPDX-License-Identifier: MIT OR Apache-2.0
"""Action spaces of any head kind for the adapters: the pool's action space
as a Gymnasium space, and structured actions as the native rows.

``layout()["action_tree"]`` describes the space in declaration order:
``("discrete", n)``, ``("multi_discrete", nvec)``, ``("multi_binary",
shape)``, ``("box", shape, low, high)`` (float32; ``low`` and ``high`` hold
one value or one per element), ``("dict", [(key, node), ...])`` or
``("tuple", [node, ...])``. The pool's discrete heads are the discrete,
multi-discrete and multi-binary leaves, its continuous heads the box
elements, each in tree order.

The adapters' rules, Gymnasium and PettingZoo alike: a discrete value is
an exact integer in its range (integer types, or floats with no fractional
part), refused with ``ActionError`` otherwise; a continuous value is a real
number, NaN refused, cast to float32 (nearest) and clipped to its bounds in
float32. A ``Dict`` action is read by key, in the tree's order, so the
order a mapping iterates in does not matter; extra or missing keys are
refused.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from tessera_rl import _native


def host_tree(nvec, bounds) -> tuple:
    """The tree of a layout without one (a host environment): discrete heads
    only, or one continuous head."""
    if bounds is not None:
        return ("box", [1], [float(bounds[0])], [float(bounds[1])])
    if len(nvec) == 1:
        return ("discrete", int(nvec[0]))
    return ("multi_discrete", [int(n) for n in nvec])


def wire(discrete: np.ndarray, continuous: np.ndarray):
    """The native step's argument for rows of a pool's heads: int32 bytes,
    float32 bytes, or both as a tuple when the pool has both kinds."""
    has_discrete, has_continuous = discrete.shape[-1] > 0, continuous.shape[-1] > 0
    if has_discrete and has_continuous:
        return (discrete.tobytes(), continuous.tobytes())
    if has_continuous:
        return continuous.tobytes()
    return discrete.tobytes()


def _shape(node) -> tuple[int, ...]:
    return tuple(int(d) for d in node[1])


def _box_bounds(node) -> tuple[np.ndarray, np.ndarray]:
    """A box's float32 bounds per element (exact: the engine accepts only
    bounds exact in float32)."""
    shape = _shape(node)
    low, high = (np.asarray(v, dtype=np.float64).astype(np.float32) for v in (node[2], node[3]))
    return np.broadcast_to(low, shape).copy(), np.broadcast_to(high, shape).copy()


def _count(node) -> tuple[int, int]:
    """``(discrete heads, continuous heads)`` of ``node``."""
    kind = node[0]
    if kind == "discrete":
        return 1, 0
    if kind == "multi_discrete":
        return len(node[1]), 0
    if kind == "multi_binary":
        return int(np.prod(_shape(node), dtype=np.int64)), 0
    if kind == "box":
        return 0, int(np.prod(_shape(node), dtype=np.int64))
    inner = [n for _, n in node[1]] if kind == "dict" else list(node[1])
    counts = [_count(n) for n in inner]
    return sum(d for d, _ in counts), sum(c for _, c in counts)


class ActionTree:
    """One agent's action space, from ``layout()["action_tree"]``."""

    def __init__(self, node):
        self.node = node
        #: Discrete and continuous heads per agent.
        self.discrete, self.continuous = _count(node)

    def space(self):
        """The Gymnasium space of one agent's action."""
        return _space(self.node)

    def rows(self, value: Any, batch: int | None) -> tuple[np.ndarray, np.ndarray]:
        """``value`` as ``(discrete, continuous)`` rows: int32 ``(rows,
        discrete heads)`` and float32 ``(rows, continuous heads)``, checked
        and clipped by the adapters' rules. ``batch`` is the leading
        dimension of every leaf (a vector environment's ``num_envs``), or
        ``None`` for one agent's action (one row)."""
        lead = () if batch is None else (int(batch),)
        n = 1 if batch is None else int(batch)
        discrete: list[np.ndarray] = []
        continuous: list[np.ndarray] = []
        _walk(self.node, value, lead, "action", True, discrete, continuous)
        d = np.concatenate([x.reshape(n, -1) for x in discrete], axis=1) if discrete else np.zeros((n, 0))
        c = np.concatenate([x.reshape(n, -1) for x in continuous], axis=1) if continuous else np.zeros((n, 0))
        return np.ascontiguousarray(d, dtype="<i4"), np.ascontiguousarray(c, dtype="<f4")


def _space(node):
    from gymnasium import spaces

    kind = node[0]
    if kind == "discrete":
        return spaces.Discrete(int(node[1]))
    if kind == "multi_discrete":
        return spaces.MultiDiscrete(np.asarray(node[1], dtype=np.int64))
    if kind == "multi_binary":
        return spaces.MultiBinary(list(_shape(node)))
    if kind == "box":
        low, high = _box_bounds(node)
        return spaces.Box(low=low, high=high, shape=_shape(node), dtype=np.float32)
    if kind == "dict":
        # A sequence of pairs keeps the engine's order.
        return spaces.Dict([(key, _space(inner)) for key, inner in node[1]])
    return spaces.Tuple(tuple(_space(inner) for inner in node[1]))


def _array(value, where: str) -> np.ndarray:
    try:
        return np.asarray(value)
    except (TypeError, ValueError) as e:
        raise _native.ActionError(f"{where} is not an array: {e}") from None


def _check_shape(arr: np.ndarray, want: tuple[int, ...], where: str) -> None:
    if arr.shape != want:
        raise _native.ActionError(f"{where} has shape {want}, not {arr.shape}")


_I32_MAX = int(np.iinfo(np.int32).max)


def _exact_ints(arr: np.ndarray, high: np.ndarray | int, where: str, binary: bool = False) -> np.ndarray:
    """Exact integers in ``[0, high)`` and in the int32 range, as int64;
    booleans only for a multi-binary leaf."""
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)):
            raise _native.ActionError(f"{where} must be finite")
        if not np.all(arr == np.trunc(arr)):
            raise _native.ActionError(f"{where}: discrete actions must be integers")
    elif arr.dtype.kind not in ("iub" if binary else "iu") and arr.size:
        raise _native.ActionError(f"{where} must be integers, got dtype {arr.dtype}")
    if arr.size and (arr.min() < 0 or arr.max() > _I32_MAX or np.any(arr >= high)):
        raise _native.ActionError(f"{where} is out of range")
    return arr.astype(np.int64)


def _walk(node, value, lead: tuple[int, ...], where: str, root: bool, discrete: list, continuous: list) -> None:
    kind = node[0]
    if kind == "dict":
        if not isinstance(value, Mapping):
            raise _native.ActionError(f"{where} is a mapping of {[k for k, _ in node[1]]}, not {type(value).__name__}")
        keys = [key for key, _ in node[1]]
        extra = [k for k in value if k not in keys]
        missing = [k for k in keys if k not in value]
        if extra or missing:
            raise _native.ActionError(f"{where}: keys {keys} expected; missing {missing}, unknown {extra}")
        for key, inner in node[1]:
            _walk(inner, value[key], lead, f"{where}[{key!r}]", False, discrete, continuous)
        return
    if kind == "tuple":
        if not isinstance(value, (tuple, list)) or len(value) != len(node[1]):
            raise _native.ActionError(f"{where} is a tuple of {len(node[1])} actions")
        for k, (inner, item) in enumerate(zip(node[1], value, strict=True)):
            _walk(inner, item, lead, f"{where}[{k}]", False, discrete, continuous)
        return
    arr = _array(value, where)
    if kind == "discrete":
        _check_shape(arr, lead, where)
        discrete.append(_exact_ints(arr, int(node[1]), where))
    elif kind == "multi_discrete":
        nvec = np.asarray(node[1], dtype=np.int64)
        _check_shape(arr, (*lead, len(nvec)), where)
        discrete.append(_exact_ints(arr, nvec, where))
    elif kind == "multi_binary":
        _check_shape(arr, (*lead, *_shape(node)), where)
        discrete.append(_exact_ints(arr, 2, where, binary=True))
    else:
        shape = _shape(node)
        if root and shape == (1,) and arr.shape == lead:
            # One continuous head: a scalar per row is accepted too.
            arr = arr.reshape((*lead, 1))
        _check_shape(arr, (*lead, *shape), where)
        if arr.dtype.kind not in "fiu":
            raise _native.ActionError(f"{where}: continuous actions must be real numbers, got dtype {arr.dtype}")
        if arr.dtype.kind == "f" and np.isnan(arr).any():
            raise _native.ActionError(f"{where} must not be NaN")
        with np.errstate(over="ignore"):
            acts = arr.astype(np.float32)
        low, high = _box_bounds(node)
        continuous.append(np.clip(acts, low, high).astype(np.float32))
