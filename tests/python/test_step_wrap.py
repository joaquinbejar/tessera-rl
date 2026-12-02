# SPDX-License-Identifier: MIT OR Apache-2.0
"""The per-call wrap of a step (#837): the borrowed fast path gives the same
``Step`` (type, fields, keys, dtypes, shapes, values) as an owned pool on the
same seed, with read-only arrays, for environments with masks, several
agents, several observation leaves and a privileged state; and the
``terminal_observations`` error of a pool without same-step reset is the
same as before."""

import numpy as np
import pytest

import tessera_rl as t
from tessera_rl import _native
from tessera_rl._env import Step

CASES = [
    ("tessera/CartPole-v1", {}),
    ("tessera/Connect4-v1", {}),
    ("tessera/Tag-v1", {}),
    ("tessera/RTS-v1", {}),
    ("tessera/Leduc-v1", {"privileged_state": True}),
]


def pair(env_id, extra):
    return [
        t.make(env_id, num_envs=3, seed=7, outputs=outputs, workers=0, **extra)
        for outputs in ("borrowed", "owned")
    ]


def check_same(b: Step, o: Step):
    assert type(b) is Step and type(o) is Step
    assert b._fields == o._fields == Step._fields
    assert list(b.observations) == list(o.observations)
    for name in o.observations:
        bo, oo = b.observations[name], o.observations[name]
        assert isinstance(bo, np.ndarray) and not bo.flags.writeable
        assert (bo.dtype, bo.shape) == (oo.dtype, oo.shape)
        assert np.array_equal(bo, oo)
    for field in Step._fields[1:]:
        bv, ov = getattr(b, field), getattr(o, field)
        if ov is None:
            assert bv is None, field
            continue
        assert isinstance(bv, np.ndarray) and not bv.flags.writeable, field
        assert (bv.dtype, bv.shape) == (ov.dtype, ov.shape), field
        assert np.array_equal(bv, ov), field


@pytest.mark.parametrize(("env_id", "extra"), CASES, ids=[c[0] for c in CASES])
def test_step_wrap_borrowed_equals_owned_on_reset(env_id, extra):
    b, o = pair(env_id, extra)
    try:
        check_same(b.reset(), o.reset())
        if extra.get("privileged_state"):
            sb, so = b.state, o.state
            assert sb is not None and so is not None
            assert list(sb) == list(so)
            for name in so:
                assert np.array_equal(sb[name], so[name])
    finally:
        b.close()
        o.close()


def test_step_wrap_borrowed_equals_owned_over_steps():
    b, o = pair("tessera/CartPole-v1", {})
    try:
        b.reset()
        o.reset()
        acts = np.array([1, 0, 1], dtype=np.int32)
        for _ in range(20):
            check_same(b.step(acts), o.step(acts))
    finally:
        b.close()
        o.close()


@pytest.mark.parametrize("outputs", ["borrowed", "owned"])
def test_step_wrap_terminal_observations_without_same_step_reset_is_refused(outputs):
    env = t.make("tessera/CartPole-v1", num_envs=2, seed=1, outputs=outputs, workers=0)
    try:
        env.reset()
        env.step(np.ones(2, dtype=np.int32))
        with pytest.raises(_native.ArgumentError, match='terminal_observations needs auto_reset="same_step"'):
            _ = env.terminal_observations
    finally:
        env.close()
