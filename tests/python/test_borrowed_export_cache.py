# SPDX-License-Identifier: MIT OR Apache-2.0
"""#824: a Sync environment builds the exports of its borrowed views once and
clones them per call. Each call still makes new view objects with that call's
generation (SPEC 5.3 rule 5, ADR-0003); these tests pin that the cached path
reads the same rows as the owned path, keeps staleness and generations per
view, and behaves across a fork."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import tessera_rl as t

FIELDS = [
    "rewards",
    "agent_terminated",
    "agent_truncated",
    "alive",
    "acting",
    "slot_generations",
    "episode_terminated",
    "episode_truncated",
    "episode_return",
    "episode_length",
]


def twins(n=5, seed=11):
    a = t.make("tessera/CartPole-v1", num_envs=n, seed=seed, outputs="borrowed", workers=0)
    b = t.make("tessera/CartPole-v1", num_envs=n, seed=seed, outputs="owned", workers=0)
    a.reset()
    b.reset()
    return a, b


def test_cached_borrowed_views_read_the_same_values_as_owned_outputs_every_step():
    a, b = twins()
    rng = np.random.default_rng(3)
    for _ in range(200):
        acts = rng.integers(0, 2, size=a.num_envs, dtype=np.int32)
        sa, sb = a.step(acts), b.step(acts)
        np.testing.assert_array_equal(sa.observations["obs"], sb.observations["obs"])
        np.testing.assert_array_equal(sa.rewards, sb.rewards)
        np.testing.assert_array_equal(sa.episode_terminated, sb.episode_terminated)
        np.testing.assert_array_equal(sa.episode_truncated, sb.episode_truncated)
        raw, owned = a._native.outputs(), b._native.outputs()
        # The owned dict carries no episode statistics; compare every field
        # both dicts carry (at least the eight per-step fields).
        keys = [key for key in FIELDS if key in owned]
        assert len(keys) >= 8, keys
        for key in keys:
            assert np.asarray(raw[key]).tobytes() == bytes(owned[key]), key


def test_each_call_makes_new_views_with_their_own_generation_and_staleness():
    a, _ = twins()
    first = a._native.outputs()
    a.step(np.ones(a.num_envs, dtype=np.int32))
    second = a._native.outputs()
    for key in ["rewards", "episode_return", "alive"]:
        assert first[key] is not second[key]
        assert first[key].generation() < second[key].generation()
        assert first[key].is_stale() and not second[key].is_stale()
        old, new = np.asarray(first[key]), np.asarray(second[key])
        assert old.shape == new.shape and old.strides == new.strides and old.dtype == new.dtype
        assert old.__array_interface__["data"][0] == new.__array_interface__["data"][0]


def test_cached_views_export_dlpack_and_survive_close():
    a, _ = twins()
    view = a._native.outputs()["rewards"]
    imported = np.from_dlpack(view)
    assert imported.shape == np.asarray(view).shape
    a.close()
    assert np.asarray(view).shape == imported.shape


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_cached_views_across_a_fork_are_stale_in_the_child_and_fresh_in_the_parent(tmp_path):
    body = textwrap.dedent(
        """
        import os, sys
        import numpy as np
        import tessera_rl as t
        env = t.make("tessera/CartPole-v1", num_envs=4, seed=5, outputs="borrowed", workers=0)
        env.reset()
        env.step(np.ones(4, dtype=np.int32))
        view = env._native.outputs()["rewards"]
        pid = os.fork()
        if pid == 0:
            ok = t.is_stale(view)
            try:
                env._native.outputs()
            except t.ForkError:
                pass
            else:
                ok = False
            os._exit(0 if ok else 9)
        _, status = os.waitpid(pid, 0)
        assert not t.is_stale(view)
        env.step(np.zeros(4, dtype=np.int32))
        again = env._native.outputs()["rewards"]
        assert t.is_stale(view) and not t.is_stale(again)
        print("CHILD", status, flush=True)
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", body],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=int(os.environ.get("FORK_TEST_TIMEOUT", "60")),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "CHILD 0\n" in proc.stdout, proc.stdout + proc.stderr
