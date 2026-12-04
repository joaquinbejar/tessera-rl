# SPDX-License-Identifier: MIT OR Apache-2.0
"""PUCT search over a Tessera environment, with a Python
evaluator, and an optional Gumbel root.

``Search.run(evaluator)`` performs one search call. The evaluator is called
once per batch of leaves as ``evaluator(obs, legal, hashes)``:

- ``obs``: the observation of the player to move at each leaf, an array of
  shape ``(n, *obs_shape)`` (a dict of arrays for environments with several
  observation leaves; a ``Set`` contributes its item leaves and its
  ``<name>_mask`` bool leaf, absent slots zero, see ``Search.sets``);
- ``legal``: ``(n, actions)`` bool, that player's legal actions;
- ``hashes``: ``(n,)`` uint64, each leaf's record hash (for canned or
  table evaluators), or ``None`` when the call is ``run(evaluator,
  hashes=False)``: the engine then neither computes nor sends them, which
  saves a hash pass over every leaf record per batch (#819). The evaluator
  still gets three positional arguments; search results do not depend on
  the flag.

It returns ``(priors, values)``: priors ``(n, actions)`` over **all** actions,
each row summing to 1, and values ``(n,)`` in ``[-1, 1]`` from the view of
the player to move at the leaf, both C-contiguous float64 in native byte
order (the wire format: nothing is cast or broadcast, see
``_wire_problem``). The engine validates them, drops the illegal priors
and renormalizes over the legal ones.

The inputs are fresh arrays owned by Python for every batch: an evaluator
may keep them, and they never change afterwards.

The record hashes identify perfect-information states only. They are
exposed for Connect Four; an imperfect-information environment would leak
hidden state through them, and is not searchable from here without
``Determinize``.

A call is all or nothing: if the evaluator raises an ``Exception`` or
returns an invalid response, the call raises ``EvaluatorError`` (with the
evaluator's own exception as its ``__cause__``), and the tree and the call
counter are as before the call. A ``BaseException`` that is not an
``Exception`` (``KeyboardInterrupt``, ``SystemExit``) rolls the call back
the same way and is raised again unchanged.

The evaluator runs under the caller's floating-point controls (it
is called through a callout); the search arithmetic, including the
validation of each response, runs under the canonical ones, and the
caller's controls are restored when ``run`` returns or raises. The
interpreter stays attached for the whole call, which holds the search
object: a nested or concurrent call on it raises ``ConcurrencyError``.
Pending signals are checked before every batch, including batches whose
leaves are all terminal and call no evaluator. That poll is not an
evaluator failure: whatever a signal handler raises, ``KeyboardInterrupt``
or an ``Exception`` subclass alike, rolls the call back and is raised
unchanged. Building the evaluator's arguments and reading its response
allocate: the engine's zero-allocation guarantee covers the search itself,
not the Python boundary.

The Gumbel root (``root="gumbel"``, with ``gumbel_m``, ``c_visit`` and
``c_scale``) replaces PUCT at the root by Gumbel-top-k sampling with
sequential halving; interior nodes stay PUCT. After a call,
``improved_policy()`` is the training target ``pi'`` and ``considered()``
the sampled actions. It refuses Dirichlet root noise (``noise_alpha``) and
``select_action`` with ``temperature > 0`` (the Gumbel draw already is the
sampling). The evaluator protocol is unchanged. Under the Gumbel root, a
search whose root was reached by rerooting a kept subtree evaluates that
root once more (one extra row); no method here reroots (``set_root``
starts a fresh tree, evaluated under both roots), so from Python the rows
per call are the same as under PUCT.
"""

from __future__ import annotations

import os
import types
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tessera_rl import _native
from tessera_rl._env import make


def _wire_problem(response, n: int, actions: int) -> str | None:
    """Why ``response`` is not the wire format, or ``None``.

    The wire format is strict: a 2-tuple of buffer-protocol objects, each C
    contiguous, of native-byte-order float64 (format ``"d"``), with shapes
    exactly ``(n, actions)`` and ``(n,)``. Nothing is converted, cast or
    broadcast: a float32 or complex array, a list, a transposed view or a
    wrong shape is rejected (``EvaluatorError``).
    """
    if not isinstance(response, tuple) or len(response) != 2:
        return "the evaluator must return a (priors, values) tuple"
    for name, obj, shape in (("priors", response[0], (n, actions)), ("values", response[1], (n,))):
        try:
            view = memoryview(obj)
        except TypeError:
            return f"{name} must support the buffer protocol (a NumPy array), not {type(obj).__name__}"
        if view.format != "d":
            return f"{name} must be float64 in native byte order, not format {view.format!r}"
        if not view.c_contiguous:
            return f"{name} must be C-contiguous"
        if tuple(view.shape) != shape:
            return f"{name} must have shape {shape}, not {tuple(view.shape)}"
    return None


def _check_hashes(hashes) -> None:
    """``hashes`` must be an exact ``bool``, as the native side requires;
    nothing is coerced."""
    if type(hashes) is not bool:
        raise TypeError(f"hashes must be a bool, not {type(hashes).__name__}")


def _bridge(evaluator, actions: int, leaves, obs_bytes: int, raised: list):
    """The native callback around ``evaluator``: it decodes one batch,
    calls the evaluator and encodes its response, keeping the evaluator's
    own exception in ``raised``."""

    def call(obs: bytes, legal: bytes, hashes: bytes | None, n: int):
        try:
            # Each row is one leaf's observation leaves, concatenated.
            rows = np.frombuffer(obs, dtype=np.uint8).reshape((n, obs_bytes))
            arrays = {}
            at = 0
            for name, dtype, shape in leaves:
                size = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
                leaf = np.ascontiguousarray(rows[:, at : at + size])
                arrays[name] = leaf.view(dtype).reshape((n, *shape))
                at += size
            o = next(iter(arrays.values())) if len(arrays) == 1 else arrays
            m = np.frombuffer(legal, dtype=np.bool_).reshape((n, actions))
            h = None if hashes is None else np.frombuffer(hashes, dtype="<u8")
            response = evaluator(o, m, h)
            problem = _wire_problem(response, n, actions)
            if problem is not None:
                # A malformed response: native reports it as Shape.
                return (problem.encode(),)
            priors, values = response
            return (bytes(memoryview(priors)), bytes(memoryview(values)))
        except Exception as exc:
            raised.append(exc)
            raise

    return call


def _array(values, dtype) -> np.ndarray | None:
    return None if values is None else np.asarray(values, dtype=dtype)


class Search:
    """A PUCT search. ``env_id`` is the environment (``tessera/Connect4-v1``);
    options: ``capacity`` (nodes, default 4096), ``batch`` (children stepped
    per batch, default 8), ``eviction`` (``"strict"`` or ``"oldest"``),
    ``edge_capacity`` (entries of the edge arena, at least the action count;
    by default every node keeps room for every action; with it a node's
    edges take only its legal actions, and a full arena evicts under
    ``"oldest"`` or raises ``SearchError``), ``c_puct``, ``fpu``, ``virtual_loss``, ``batch_size``, ``simulations``,
    ``noise_alpha`` with ``noise_epsilon`` (root Dirichlet noise), ``seed``.

    ``root`` is ``"puct"`` (the default) or ``"gumbel"``; the Gumbel root
    takes ``gumbel_m`` (actions sampled, at least 1, default 16),
    ``c_visit`` (default 50.0) and ``c_scale`` (default 1.0), both finite
    and non-negative. Those three keywords without ``root="gumbel"``, and
    ``noise_alpha`` with it, raise ``ArgumentError`` or ``SearchError``.

    ``value`` is ``"terminal"`` (the default: values in ``[-1, 1]``, the
    final reward at terminal nodes) or ``"returns"`` (each edge backs up ``r + discount * V``, discounted step rewards plus
    the value below, with min-max normalization for selection and the
    Gumbel root). ``discount`` (finite, in ``[0, 1]``, default 1.0) needs
    ``value="returns"``. ``"returns"`` needs one mover on every path, a
    single-agent environment such as ``tessera/Gather-v1``; Connect Four
    raises ``SearchError``.

    The search starts at a fresh game; ``set_root`` moves it."""

    def __init__(self, env_id: str = "tessera/Connect4-v1", **options):
        # ``tessera/Connect4-v1`` or ``tessera/Gather-v1`` (default configs).
        self._native = _native.make_search(env_id=env_id, **options)
        layout = self._native.layout()
        self.actions: int = layout["actions"]
        self._obs_bytes: int = layout["obs_bytes"]
        probe = make(env_id)
        self._leaves = list(probe._leaves)
        #: The ``Set`` observations: ``(path, max,
        #: [item leaf indices..., mask index])``, indices into the evaluator's
        #: ``obs`` leaves; empty without sets.
        self.sets: list[tuple[str, int, list[int]]] = [
            (path, int(m), list(indices)) for path, m, indices in probe._native.layout()["sets"]
        ]
        probe.close()

    def set_root(self, record: bytes) -> None:
        """Replaces the tree by the root ``record`` (``Env.snapshot`` bytes)."""
        self._native.set_root(bytes(record))

    def run(self, evaluator, *, hashes: bool = True) -> None:
        """One search call with ``evaluator`` (see the module docs), or
        with an ``OnnxEvaluator``, which runs in Rust without a callback.
        With ``hashes=False`` the evaluator's third argument is ``None``;
        with an ``OnnxEvaluator``, which never receives hashes, the flag is
        accepted and has no effect."""
        _check_hashes(hashes)
        if isinstance(evaluator, OnnxEvaluator):
            # One session per search: built on the first call with this
            # evaluator, and again when another evaluator is passed.
            if getattr(self, "_onnx", None) is not evaluator:
                evaluator._attach(self._native)
                self._onnx = evaluator
            self._native.run_onnx()
            return
        raised = []
        call = _bridge(evaluator, self.actions, self._leaves, self._obs_bytes, raised)
        try:
            self._native.run(call, hashes)
        except Exception as exc:
            if raised and exc is raised[0]:
                # A fixed message: formatting the exception, or even naming
                # its type, can run user code that raises. The cause
                # carries both.
                raise _native.EvaluatorError("the evaluator raised") from exc
            raise

    def root_visits(self) -> np.ndarray:
        """The visit count of every root action."""
        return np.asarray(self._native.root_visits(), dtype=np.uint32)

    def select_action(self, temperature: float = 0.0) -> int:
        """The most visited action at 0, else a draw proportional to
        ``N^(1/T)`` from the last call's search stream. Under the Gumbel
        root: the sequential-halving winner, and ``temperature`` must be 0
        (``SearchError`` otherwise)."""
        return self._native.select_action(float(temperature))

    def improved_policy(self) -> np.ndarray | None:
        """The last Gumbel call's improved policy ``pi'``: float64 of shape
        ``(actions,)``, summing to 1 over the root's legal actions and 0 on
        the illegal ones. ``None`` under PUCT, before the first call and
        after ``set_root``. A fresh array on every call."""
        return _array(self._native.improved_policy(), np.float64)

    def considered(self) -> np.ndarray | None:
        """The actions the last Gumbel call sampled (``S_0``), in
        descending ``g + logit`` order: uint32 of shape ``(min(gumbel_m,
        legal),)``. ``None`` as for ``improved_policy``."""
        return _array(self._native.considered(), np.uint32)

    @property
    def calls(self) -> int:
        """Completed search calls."""
        return self._native.calls()

    def tree_hash(self) -> int:
        """A digest of the whole tree (for tests of determinism)."""
        return self._native.tree_hash()

    @property
    def is_privileged(self) -> bool:
        """Whether the search reads the full state of an
        imperfect-information environment, hidden cards included. Always
        ``False`` for perfect-information environments."""
        return self._native.is_privileged()


class GroupFailure(NamedTuple):
    """The last failed group call: the slot it belongs to (``None`` for an
    evaluator failure or an interruption), its message, and whether the
    exception raised was the user's own (the evaluator's or a signal
    handler's), which is never modified."""

    slot: int | None
    message: str
    user_raised: bool


class SearchGroup:
    """Independent PUCT (or Gumbel-root) searches whose leaves share one evaluator call per
    round, for self-play throughput.

    ``trees`` slots, each a full ``Search`` with its own tree, counter and
    search stream. ``options`` are shared, and ``slot_options``, a list of
    one dict per slot, updates them per slot (``root``, ``gumbel_m``,
    ``c_visit`` and ``c_scale`` included; the Gumbel keywords need
    ``root="gumbel"`` in the same dict or before it). A group call runs one search
    call on every active slot, interleaved in slot order. There is one
    root batch, then each slot's root noise. Each round then collects every
    slot's leaves, makes one evaluator call on the concatenated batch
    (rows in slot order), validates every slot's rows, and backs every slot
    up. The evaluator is the ``Search`` one, and sees the concatenated
    batch. A round of terminal leaves only makes no evaluator call.

    With an evaluator whose answer for a leaf depends on that leaf alone
    (a canned one), every slot's result equals a ``Search`` started from
    the same state. A learned network is in general not batch-invariant,
    so its results can depend on the other slots in the batch. They are
    repeatable only for the identical group on the same machine. Gate and
    held-out evaluation use ``Search``.

    A call is all or nothing: any failure rolls every participating slot
    back. The evaluator's own exception is raised as ``EvaluatorError``
    with it as ``__cause__``, and ``.slot`` is ``None``. A ``BaseException``
    that is not an ``Exception``, and anything a signal handler raises, is
    raised unchanged. Errors the group creates itself carry ``.slot``:
    a bad row, an engine error, or a missing or terminal root. The
    exceptions of user code are never modified; ``last_failure()`` gives
    the slot of any failure. While a call runs, every other method raises
    ``ConcurrencyError``.
    """

    def __init__(self, trees: int, env_id: str = "tessera/Connect4-v1", slot_options=None, **options):
        if slot_options is not None:
            slot_options = [dict(o) for o in slot_options]
        self._native = _native.make_search_group(trees=trees, env_id=env_id, slot_options=slot_options, **options)
        layout = self._native.layout()
        self.trees: int = layout["trees"]
        self.actions: int = layout["actions"]
        self.memory_bytes: int = layout["memory_bytes"]
        self._obs_bytes: int = layout["obs_bytes"]
        probe = make(env_id)
        self._leaves = list(probe._leaves)
        probe.close()

    def set_root(self, i: int, record: bytes) -> None:
        """Replaces slot ``i``'s tree by the root ``record``."""
        self._native.set_root(i, bytes(record))

    def set_active(self, i: int, flag: bool) -> None:
        """Whether slot ``i`` takes part in the next call."""
        self._native.set_active(i, bool(flag))

    def active(self, i: int) -> bool:
        return self._native.active(i)

    def run(self, evaluator, *, hashes: bool = True) -> None:
        """One group call with ``evaluator``; with ``hashes=False`` its
        third argument is ``None``."""
        _check_hashes(hashes)
        raised = []
        call = _bridge(evaluator, self.actions, self._leaves, self._obs_bytes, raised)
        try:
            self._native.run(call, hashes)
        except Exception as exc:
            if raised and exc is raised[0]:
                err = _native.EvaluatorError("the evaluator raised")
                err.slot = None
                raise err from exc
            failure = self._native.last_failure()
            if failure is not None and not failure[2] and isinstance(exc, _native.TesseraError):
                # An error the group created itself (never the user's).
                exc.slot = failure[0]
            raise

    def last_failure(self) -> GroupFailure | None:
        """The last failed call, or ``None``; cleared when a call starts."""
        f = self._native.last_failure()
        return None if f is None else GroupFailure(*f)

    def root_visits(self, i: int) -> np.ndarray:
        return np.asarray(self._native.root_visits(i), dtype=np.uint32)

    def select_action(self, i: int, temperature: float = 0.0) -> int:
        return self._native.select_action(i, float(temperature))

    def improved_policy(self, i: int) -> np.ndarray | None:
        """Slot ``i``'s ``Search.improved_policy``."""
        return _array(self._native.improved_policy(i), np.float64)

    def considered(self, i: int) -> np.ndarray | None:
        """Slot ``i``'s ``Search.considered``."""
        return _array(self._native.considered(i), np.uint32)

    def calls(self, i: int) -> int:
        return self._native.calls(i)

    def tree_hash(self, i: int) -> int:
        return self._native.tree_hash(i)


# The ONNX Runtime version the `[onnx]` extra installs and the evaluator
# accepts, exactly (ADR-0057; tied to compat/targets.toml and the extra by
# a test).
ONNXRUNTIME_VERSION = "1.31.1"

_LIBRARY_NAMES = {
    "linux": f"libonnxruntime.so.{ONNXRUNTIME_VERSION}",
    "darwin": f"libonnxruntime.{ONNXRUNTIME_VERSION}.dylib",
}


def _default_library() -> str:
    """The library of the installed ``onnxruntime`` package, found without
    importing it (its import would load a second runtime)."""
    import importlib.util
    import sys

    name = _LIBRARY_NAMES.get(sys.platform)
    if name is None:
        raise _native.OnnxError(
            f"the ONNX evaluator is not available on {sys.platform} (ADR-0057)"
        )
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        raise _native.OnnxError(
            "onnxruntime is not installed: install tessera-rl[onnx], "
            "or pass library= the path of an ONNX Runtime "
            f"{ONNXRUNTIME_VERSION} library"
        )
    root = Path(next(iter(spec.submodule_search_locations)))
    return str(root / "capi" / name)


class OnnxEvaluator:
    """An ONNX model as a search evaluator, for ``Search.run``.

    ``model`` is the ``.onnx`` file, read once per search under
    ``max_model_bytes`` (default 256 MiB); external-data files are refused.
    ``library`` is the ONNX Runtime library; by default the one of the
    installed ``onnxruntime`` package (``pip install tessera-rl[onnx]``),
    located here without importing that package.

    Construction loads ONNX Runtime once per process, and refuses with
    ``OnnxError`` unless ``ORT_DISABLE_TELEMETRY=1`` is already set in the
    environment, which is only read; ``accept_telemetry=True`` loads it
    without that variable, and ONNX Runtime may then record telemetry.

    Results are repeatable only on the same machine, with the same model
    and library bytes, at one thread; ``provenance``
    records what they depend on.
    """

    def __init__(
        self,
        model,
        *,
        library=None,
        accept_telemetry: bool = False,
        max_model_bytes: int | None = None,
    ):
        self._model = str(Path(model))
        self._accept = bool(accept_telemetry)
        self._max = max_model_bytes
        if library is None:
            library = _default_library()
        self._library = str(Path(library))
        self._runtime = _native.onnx_load(
            library=self._library, accept_telemetry=self._accept
        )
        self._provenance = None

    @property
    def provenance(self):
        """What the results depend on: model and library sha256, library
        path and version, provider, threads, optimization level, whether
        telemetry was accepted, CPU; a read-only mapping, ``None`` before
        the first search call."""
        return self._provenance

    def _attach(self, native) -> None:
        kwargs = {
            "model": self._model,
            "library": self._library,
            "accept_telemetry": self._accept,
        }
        if self._max is not None:
            kwargs["max_model_bytes"] = int(self._max)
        self._provenance = types.MappingProxyType(native.attach_onnx(**kwargs))


class OnnxOpponents:
    """ONNX models that play a league's ONNX policies, for
    ``tessera_rl.make(..., league=league, onnx_opponents=...)``.

    A league names an ONNX policy by its content hash (the first 16 bytes of
    the sha256 of the model file, 32 hex digits): ``("onnx", hash)``. Each
    model in ``models`` is identified the same way; every ONNX policy of the
    league must be served by one of them (``ArgumentError``, naming the
    policy, at ``make``), and models no policy names are loaded and unused.
    A model's one output ``actions`` (``int64``, ``[batch]`` or
    ``[batch, 1]``) is the action of each row; discrete action spaces only.

    ``library``, ``accept_telemetry`` and ``max_model_bytes`` are as for
    ``OnnxEvaluator``: construction loads ONNX Runtime once per process and
    refuses with ``OnnxError`` unless ``ORT_DISABLE_TELEMETRY=1`` is already
    set, or ``accept_telemetry=True``.

    Determinism: results with ONNX opponents are repeatable only in the
    ONNX evaluator's class: the same machine, the same library and model bytes,
    one thread, and the same batch composition (``num_envs``, seeds and
    league); never across platforms. ``provenance`` records what they
    depend on, per content hash.
    """

    def __init__(
        self,
        models,
        *,
        library=None,
        accept_telemetry: bool = False,
        max_model_bytes: int | None = None,
    ):
        # Paths cross to the native side as `os.fsencode` bytes, so any
        # name the filesystem allows (newlines, non-UTF-8 bytes) works.
        self._models = [os.fsencode(m) for m in models]
        if not self._models:
            raise _native.ArgumentError("OnnxOpponents needs at least one model")
        self._accept = bool(accept_telemetry)
        self._max = max_model_bytes
        if library is None:
            library = _default_library()
        self._library = str(Path(library))
        self._runtime = _native.onnx_load(
            library=self._library, accept_telemetry=self._accept
        )
        provenance = {}
        for model in self._models:
            kwargs = {
                "model": model,
                "library": self._library,
                "accept_telemetry": self._accept,
            }
            if self._max is not None:
                kwargs["max_model_bytes"] = int(self._max)
            p = dict(_native.onnx_model_provenance(**kwargs))
            provenance[p.pop("content_hash")] = types.MappingProxyType(p)
        self._provenance = provenance

    @property
    def provenance(self):
        """Each model's provenance (as ``OnnxEvaluator.provenance``) by its
        content hash, read at construction: a preview, a read-only mapping.
        ``make`` loads the files again, and the pool's
        ``Env.onnx_provenance`` records what it actually loaded."""
        return types.MappingProxyType(dict(self._provenance))

    def _native_kwargs(self) -> dict:
        out = {
            "onnx_models": list(self._models),
            "onnx_library": self._library,
            "onnx_accept_telemetry": self._accept,
        }
        if self._max is not None:
            out["onnx_max_model_bytes"] = int(self._max)
        return out


def joint_log_prior(logits, nvec, parents=None, active=None, legal=None) -> np.ndarray:
    """The joint log-prior of a ``MultiDiscrete`` action.

    Search sees ``MultiDiscrete(nvec)`` as one head of ``J = prod(nvec)``
    joint actions, mixed radix with the first head most significant (the
    C order of ``np.unravel_index``). A conditional head unused under its
    parents' values is *inactive*; only the canonical joint, with every
    inactive head at 0, stands for the game action.

    - ``logits``: one array per head; a head with parents ``(p1, p2)`` has
      shape ``(nvec[p1], nvec[p2], nvec[h])`` (``(nvec[p1], nvec[h])`` with
      one parent, ``(nvec[h],)`` with none), as SPEC 11.3 lays out masks.
    - ``parents``: one tuple of earlier head indices per head (default: no
      parents).
    - ``active``: ``active(head, parent_values) -> bool`` as
      ``ActionMask::head_active`` (default: every head active).
    - ``legal``: ``(J,)`` bool, the legal joints the evaluator receives
      (default: every canonical joint).

    Returns ``(J,)`` float64: the sum of each active head's log-softmax
    under its parents' values, ``-inf`` off the legal canonical joints,
    renormalized over them. ``np.exp`` of it is a valid prior row.
    """
    nvec = tuple(int(n) for n in nvec)
    heads = len(nvec)
    if heads == 0 or len(logits) != heads:
        raise ValueError("one logits array per head is required")
    parents = [tuple(p) for p in parents] if parents is not None else [()] * heads
    if len(parents) != heads:
        raise ValueError("one parents tuple per head is required")
    joint = int(np.prod(nvec))
    values = np.unravel_index(np.arange(joint), nvec)
    total = np.zeros(joint)
    canonical = np.ones(joint, dtype=bool)
    for h, (n, ps) in enumerate(zip(nvec, parents)):
        if len(ps) > 2 or any(not 0 <= p < h for p in ps):
            raise ValueError(f"head {h}: parents must be at most two earlier heads")
        shape = tuple(nvec[p] for p in ps) + (n,)
        x = np.asarray(logits[h], dtype=np.float64)
        if x.shape != shape:
            raise ValueError(f"head {h}: logits of shape {x.shape}, expected {shape}")
        m = x.max(axis=-1, keepdims=True)
        log_softmax = x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))
        index = tuple(values[p] for p in ps) + (values[h],)
        on = np.ones(joint, dtype=bool)
        if active is not None:
            pv = np.stack([values[p] for p in ps], axis=1) if ps else np.zeros((joint, 0), dtype=np.intp)
            cache: dict[tuple[int, ...], bool] = {}
            for i, key in enumerate(map(tuple, pv.tolist())):
                if key not in cache:
                    padded = (list(key) + [0, 0])[:2]
                    cache[key] = bool(active(h, padded))
                on[i] = cache[key]
        canonical &= on | (values[h] == 0)
        total += np.where(on, log_softmax[index], 0.0)
    ok = canonical
    if legal is not None:
        legal = np.asarray(legal, dtype=bool)
        if legal.shape != (joint,):
            raise ValueError(f"legal of shape {legal.shape}, expected {(joint,)}")
        ok = ok & legal
    if not ok.any():
        raise ValueError("no legal canonical joint")
    out = np.full(joint, -np.inf)
    kept = total[ok]
    m = kept.max()
    out[ok] = kept - m - np.log(np.exp(kept - m).sum())
    return out
