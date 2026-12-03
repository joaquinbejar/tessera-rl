# SPDX-License-Identifier: MIT OR Apache-2.0
"""#152 E2: an exact ndarray of C-contiguous little-endian int32 reaches the
native step as a memoryview, with no Python pass over it. Every other input
keeps the converting path; errors stay ``ActionError`` before the pool is
touched."""

import ctypes
import struct

import numpy as np
import pytest

import tessera_rl as t


def cartpole(n=2, seed=7):
    env = t.make("tessera/CartPole-v1", num_envs=n, seed=seed)
    env.reset()
    return env


class _Recorder:
    """Wraps an environment's native object; records what ``step`` got."""

    def __init__(self, native):
        self._inner = native
        self.kinds = []

    def step(self, acts):
        self.kinds.append(type(acts).__name__)
        return self._inner.step(acts)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def recorded(env):
    rec = _Recorder(env._native)
    env._native = rec
    return rec


@pytest.mark.parametrize(
    ("actions", "kind"),
    [
        (np.ones((2, 1), dtype="<i4"), "memoryview"),
        (np.ones(2, dtype=np.int32), "memoryview"),
        (np.ones((2, 1), dtype=np.int64), "bytes"),
        (np.ones((2, 1), dtype=">i4"), "bytes"),
        (np.ones((4, 1), dtype=np.int32)[::2], "bytes"),
        (np.ones((1, 2), dtype=np.int32).T, "memoryview"),
        (np.ones((2, 2), dtype=np.int32).T[0], "bytes"),
        (np.ones((2, 1), dtype=np.int32).view(np.matrix), "bytes"),
        ([[1], [1]], "bytes"),
    ],
)
def test_step_int32_contiguous_only_takes_the_memoryview_path(actions, kind):
    env = cartpole()
    rec = recorded(env)
    env.step(actions)
    assert rec.kinds == [kind]


def test_step_int32_and_int64_actions_give_the_same_trajectory():
    a, b = cartpole(8, 3), cartpole(8, 3)
    rng = np.random.default_rng(5)
    for _ in range(200):
        acts = rng.integers(0, 2, size=(8, 1), dtype=np.int32)
        sa, sb = a.step(acts), b.step(acts.astype(np.int64))
        for got, want in ((sa.observations["obs"], sb.observations["obs"]), (sa.rewards, sb.rewards)):
            assert np.array_equal(got, want)
        assert np.array_equal(sa.episode_terminated, sb.episode_terminated)
        assert np.array_equal(sa.episode_truncated, sb.episode_truncated)


def test_step_int32_actions_are_copied_before_the_step():
    a, b = cartpole(2, 3), cartpole(2, 3)
    acts = np.array([[1], [0]], dtype=np.int32)
    sa = a.step(acts)
    acts[:] = 0
    sb = b.step(np.array([[1], [0]], dtype=np.int64))
    assert np.array_equal(sa.observations["obs"], sb.observations["obs"])


@pytest.mark.parametrize("value", [2, -1, 2**31 - 1, -(2**31)])
def test_step_int32_out_of_head_range_raises_the_same_action_error_before_mutation(value):
    env = cartpole()
    before = env.snapshot(0)
    with pytest.raises(t.ActionError) as fast:
        env.step(np.full((2, 1), value, dtype=np.int32))
    assert env.snapshot(0) == before
    with pytest.raises(t.ActionError) as slow:
        env.step(np.full((2, 1), value, dtype=np.int64))
    assert str(fast.value) == str(slow.value)
    assert env.snapshot(0) == before


@pytest.mark.parametrize("shape", [(3, 1), (1,), (0,), ()])
def test_step_int32_wrong_count_raises_the_same_action_error_before_mutation(shape):
    env = cartpole()
    before = env.snapshot(0)
    with pytest.raises(t.ActionError) as fast:
        env.step(np.ones(shape, dtype=np.int32))
    with pytest.raises(t.ActionError) as slow:
        env.step(np.ones(shape, dtype=np.int64))
    assert str(fast.value) == str(slow.value)
    assert env.snapshot(0) == before


@pytest.mark.parametrize(
    ("view", "message"),
    [
        (memoryview(np.ones(2, dtype=np.float32)), "must hold int32"),
        (memoryview(np.ones(2, dtype=np.int64)), "must hold int32"),
        (memoryview(np.ones(2, dtype=np.uint32)), "must hold int32"),
        (memoryview(np.ones(2, dtype=">i4")), "must hold int32"),
        (memoryview(np.ones(8, dtype=np.uint8)), "must hold int32"),
        (memoryview(np.ones(4, dtype=np.int32))[::2], "must be C-contiguous"),
    ],
)
def test_native_step_refuses_a_memoryview_that_is_not_int32_c_contiguous(view, message):
    env = cartpole()
    before = env.snapshot(0)
    with pytest.raises(t.ActionError, match=message):
        env._native.step(view)
    assert env.snapshot(0) == before


def test_native_step_accepts_a_cast_int32_view():
    a, b = cartpole(2, 3), cartpole(2, 3)
    acts = np.array([1, 0], dtype=np.int32)
    a._native.step(memoryview(acts.tobytes()).cast("i"))
    b._native.step(acts.tobytes())
    assert a.snapshot(0) == b.snapshot(0)
    assert a.snapshot(1) == b.snapshot(1)


def test_native_step_a_released_memoryview_raises_value_error():
    env = cartpole()
    before = env.snapshot(0)
    view = memoryview(np.ones(2, dtype=np.int32))
    view.release()
    with pytest.raises(ValueError):
        env._native.step(view)
    assert env.snapshot(0) == before


def test_native_step_continuous_head_refuses_a_memoryview():
    env = t.make("tessera/Pendulum-v1", num_envs=2, seed=1)
    env.reset()
    with pytest.raises(TypeError, match="bytes"):
        env._native.step(memoryview(np.zeros(2, dtype=np.float32)))


def test_native_step_other_objects_still_raise_type_error():
    env = cartpole()
    for other in (bytearray(8), np.ones(2, dtype=np.int32), [1, 1]):
        with pytest.raises(TypeError, match="must be bytes"):
            env._native.step(other)


def test_step_continuous_head_int32_actions_keep_the_converting_path():
    a = t.make("tessera/Pendulum-v1", num_envs=2, seed=1)
    b = t.make("tessera/Pendulum-v1", num_envs=2, seed=1)
    a.reset()
    b.reset()
    a.step(np.array([[1], [-1]], dtype=np.int32))
    b.step(np.array([[1.0], [-1.0]], dtype=np.float32))
    assert a.snapshot(0) == b.snapshot(0)
    assert a.snapshot(1) == b.snapshot(1)


def test_step_int32_releases_the_source_buffer_before_returning():
    # The view is copied and released before the step runs (the interpreter
    # is released only after): once step() returns, no export of the
    # source is left, so it can be resized or freed.
    env = cartpole()
    raw = bytearray(np.ones(2, dtype=np.int32).tobytes())
    acts = np.frombuffer(raw, dtype=np.int32).reshape(2, 1)
    env.step(acts)
    del acts
    raw.extend(b"\0" * 4096)  # BufferError while any export is held
    arr = np.ones((2, 1), dtype=np.int32)
    env.step(arr)
    arr.resize((4096, 1), refcheck=False)
    arr[:] = 7
    del arr
    s = env.step(np.ones((2, 1), dtype=np.int32))
    assert s.rewards.shape == (2, 1)


def test_native_step_releases_a_memoryview_before_returning():
    env = cartpole()
    raw = bytearray(np.ones(2, dtype=np.int32).tobytes())
    view = memoryview(raw).cast("i")
    env._native.step(view)
    view.release()  # BufferError while any export of the view is held
    raw.extend(b"\0" * 4096)
    bad = memoryview(bytearray(12)).cast("i")
    with pytest.raises(t.ActionError):
        env._native.step(bad)
    bad.release()  # also released on the refused path


def test_native_send_pipelined_refuses_a_memoryview():
    # Only step takes a view (#152 E2); the split-phase send stays bytes-only.
    env = t.make("tessera/CartPole-v1", num_envs=4, seed=1, mode="pipelined", chunk_size=2)
    env.reset()
    part = np.ones(len(env.halves[0]), dtype=np.int32)
    with pytest.raises(TypeError, match="must be bytes"):
        env._native.send(0, memoryview(part), env._delivered)
    env._native.send(0, part.tobytes(), env._delivered)


def test_native_send_async_refuses_a_memoryview():
    env = t.make("tessera/CartPole-v1", num_envs=4, seed=1, mode="async", batch_size=2)
    env.reset()
    acts = np.ones(4, dtype=np.int32)
    with pytest.raises(TypeError, match="must be bytes"):
        env._native.send([0, 1, 2, 3], memoryview(acts), env._delivered)
    env._native.send([0, 1, 2, 3], acts.tobytes(), env._delivered)


def test_step_int32_2d_view_reaches_the_step_in_c_order():
    # The memoryview copy is made in C order (PyBuffer_ToContiguous's `order`
    # argument): a (2, 3) array whose C and Fortran bytes differ must step
    # exactly as its C-order bytes, not its Fortran-order ones.
    acts = np.array([1, 1, 1, 0, 0, 0], dtype=np.int32).reshape(2, 3)
    assert acts.tobytes("C") != acts.tobytes("F")
    view, c_order, f_order = cartpole(6, 3), cartpole(6, 3), cartpole(6, 3)
    for _ in range(5):
        view._native.step(memoryview(acts))
        c_order._native.step(acts.tobytes("C"))
        f_order._native.step(acts.tobytes("F"))
    snaps = [[e.snapshot(i) for i in range(6)] for e in (view, c_order, f_order)]
    assert snaps[0] == snaps[1]
    assert snaps[0] != snaps[2]


def test_native_step_an_empty_memoryview_is_refused_by_the_count_check():
    env = cartpole()
    before = env.snapshot(0)
    with pytest.raises(t.ActionError, match="expected 2"):
        env._native.step(memoryview(np.zeros(0, dtype=np.int32)))
    assert env.snapshot(0) == before


@pytest.mark.parametrize("fmt", ["i", "l"])
def test_native_step_int32_view_formats_match_the_bytes_path(fmt):
    # #814: the view is copied by CPython straight into the int32 actions;
    # "l" is int32 only where a C long is 4 bytes (it is refused elsewhere).
    a, b = cartpole(2, 3), cartpole(2, 3)
    raw = np.array([1, 0], dtype=np.int32).tobytes()
    view = memoryview(raw).cast(fmt) if struct.calcsize(fmt) == 4 else None
    if view is None:
        with pytest.raises(t.ActionError, match="must hold int32"):
            a._native.step(memoryview(np.ones(2, dtype=np.int64).tobytes()).cast(fmt))
        return
    a._native.step(view)
    b._native.step(raw)
    assert a.snapshot(0) == b.snapshot(0)
    assert a.snapshot(1) == b.snapshot(1)


@pytest.mark.parametrize("args", [(), (b"\x00" * 8, b"\x00" * 8)])
def test_native_step_takes_exactly_one_argument(args):
    # #814: step is METH_O; a wrong arity is CPython's TypeError, before
    # the pool is touched.
    env = cartpole()
    before = env.snapshot(0)
    with pytest.raises(TypeError):
        env._native.step(*args)
    assert env.snapshot(0) == before


def test_native_step_little_endian_prefixed_int32_view_matches_the_bytes_path():
    # #814: ctypes exports "<i", or "<l" where c_int32 is c_long (Windows,
    # #874); both prefixed little-endian forms are accepted at 4 bytes.
    a, b = cartpole(2, 3), cartpole(2, 3)
    view = memoryview((ctypes.c_int32 * 2)(1, 0))
    expected = "<l" if ctypes.c_int32 is ctypes.c_long else "<i"
    assert view.format == expected and view.itemsize == 4
    a._native.step(view)
    b._native.step(np.array([1, 0], dtype=np.int32).tobytes())
    assert a.snapshot(0) == b.snapshot(0)
    assert a.snapshot(1) == b.snapshot(1)


@pytest.mark.parametrize(
    "ctype",
    [ctypes.c_int32.__ctype_be__, ctypes.c_long, ctypes.c_int64, ctypes.c_uint32],
)
def test_native_step_refuses_other_ctypes_int_views(ctype):
    # #814: ">i", "<l" or "<q" at 8 bytes, "<I": refused before the copy.
    view = memoryview((ctype * 2)())
    if view.itemsize == 4 and view.format in ("<i", "<l"):
        pytest.skip(f"{view.format} at 4 bytes is int32 on this platform")
    env = cartpole()
    before = env.snapshot(0)
    with pytest.raises(t.ActionError, match="must hold int32"):
        env._native.step(view)
    assert env.snapshot(0) == before
