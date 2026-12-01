"""Every action head kind (#820): multi-element and multi-agent continuous
heads and mixed discrete plus continuous heads, through ``Env``, the native
wire, Gymnasium and PettingZoo, on the test-only echo environment. Each
agent observes the last action it was given: ``continuous`` (float32, 3)
and ``discrete`` (int32, 4), zeros past its heads."""

import functools
import importlib
import sys
import types

import numpy as np
import pytest

from tessera_rl import _native
from tessera_rl._env import Env

if not hasattr(_native, "_make_action_echo_probe"):
    pytest.skip("needs a test-hooks build (make py-test-hooks)", allow_module_level=True)

BOX, DICT, TUPLE, ONE = 0, 1, 2, 3
MIXED = [DICT, TUPLE]
ID = "tessera/_ActionEchoProbe"
LOW = np.array([-1.0, 0.0, -2.0], dtype=np.float32)
HIGH = np.array([1.0, 4.0, 2.0], dtype=np.float32)


def env(space, n=2, agents=2, **kw):
    native = _native._make_action_echo_probe(num_envs=n, seed=1, outputs="owned", space=space, agents=agents, **kw)
    return Env(native, kw.get("mode", "sync"))


def bits(a):
    return np.asarray(a, dtype=np.float32).tobytes()


def box_actions(n=2, agents=2):
    """Distinct in-bounds float32 values, ``(n, agents, 3)``."""
    k = np.arange(n * agents, dtype=np.float32).reshape(n, agents)
    acts = np.empty((n, agents, 3), dtype=np.float32)
    acts[..., 0] = k / 4 - 0.5
    acts[..., 1] = k / 2
    acts[..., 2] = -k / 8
    return acts


def mixed_actions(n=2, agents=2):
    """Distinct legal ``(discrete (n, agents, 3), continuous (n, agents, 2))``:
    ``move``, then two flags; then ``aim``."""
    k = np.arange(n * agents).reshape(n, agents)
    discrete = np.stack([k % 3, k % 2, 1 - k % 2], axis=-1).astype(np.int32)
    continuous = np.stack([k / 8 - 0.25, -k / 16], axis=-1).astype(np.float32)
    return discrete, continuous


# -- Env -------------------------------------------------------------------


def test_env_layout_reports_box_heads():
    with env(BOX) as e:
        assert e.action_continuous == ((-1.0, 1.0), (0.0, 4.0), (-2.0, 2.0))
        assert (e.action_nvec, e.action_bounds, e.action_choices) == ((), None, 0)


@pytest.mark.parametrize("space", MIXED)
def test_env_layout_reports_mixed_heads(space):
    with env(space) as e:
        assert e.action_continuous == ((-1.0, 1.0), (-1.0, 1.0))
        assert (e.action_nvec, e.action_bounds, e.action_choices) == ((3, 2, 2), None, 0)


def test_env_box_heads_arrive_bit_exact_per_agent():
    with env(BOX) as e:
        e.reset()
        acts = box_actions()
        out = e.step(acts).observations
        assert bits(out["continuous"]) == bits(acts)
        assert not out["discrete"].any()


@pytest.mark.parametrize("space", MIXED)
def test_env_mixed_heads_arrive_bit_exact_per_agent(space):
    with env(space) as e:
        e.reset()
        discrete, continuous = mixed_actions()
        out = e.step((discrete, continuous)).observations
        assert np.array_equal(out["discrete"][..., :3], discrete)
        assert not out["discrete"][..., 3].any()
        assert bits(out["continuous"][..., :2]) == bits(continuous)
        assert not out["continuous"][..., 2].any()


def test_env_float64_rounds_to_nearest_float32():
    with env(BOX) as e:
        e.reset()
        acts = np.full((2, 2, 3), 0.1, dtype=np.float64)
        assert bits(e.step(acts).observations["continuous"]) == bits(acts.astype(np.float32))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 4.5, -0.5])
def test_env_refuses_bad_continuous_values_in_rows_that_act(bad):
    with env(BOX) as e:
        e.reset()
        acts = box_actions()
        acts[1, 1, 1] = bad
        with pytest.raises(_native.ActionError):
            e.step(acts)
        # Nothing changed: the same pool steps the legal actions.
        assert bits(e.step(box_actions()).observations["continuous"]) == bits(box_actions())


@pytest.mark.parametrize("bad", [np.nan, np.inf, 99.0])
def test_env_accepts_any_value_in_rows_that_do_not_act(bad):
    # One initial agent: slot 1 is never alive, so its row is not read.
    with env(BOX, agents=1) as e:
        e.reset()
        acts = box_actions()
        acts[:, 1] = bad
        out = e.step(acts).observations["continuous"]
        assert bits(out[:, 0]) == bits(acts[:, 0])


@pytest.mark.parametrize("space", MIXED)
def test_env_refuses_bad_mixed_values(space):
    with env(space) as e:
        e.reset()
        discrete, continuous = mixed_actions()
        for head, value in [(0, 3), (1, 2), (2, -1)]:
            bad = discrete.copy()
            bad[0, 1, head] = value
            with pytest.raises(_native.ActionError):
                e.step((bad, continuous))
        bad = continuous.copy()
        bad[1, 0, 0] = 1.5
        with pytest.raises(_native.ActionError):
            e.step((discrete, bad))
        with pytest.raises(_native.ActionError):
            e.step((discrete + 0.5, continuous))


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.zeros((2, 2, 2)), np.zeros((2, 3)), np.zeros(12), np.zeros((2, 2, 3), dtype=bool)])
def test_env_box_refuses_bad_shapes_and_dtypes(bad):
    with env(BOX) as e:
        e.reset()
        with pytest.raises(_native.ActionError):
            e.step(bad)


@pytest.mark.parametrize("space", MIXED)
def test_env_mixed_refuses_bad_shapes(space):
    with env(space) as e:
        e.reset()
        discrete, continuous = mixed_actions()
        for bad in [
            discrete,
            [discrete, continuous],
            (discrete, continuous, continuous),
            (discrete[..., :2], continuous),
            (discrete, continuous[..., :1]),
            (discrete[:1], continuous[:1]),
        ]:
            with pytest.raises(_native.ActionError):
                e.step(bad)


def test_env_one_head_reports_bounds_for_two_agents():
    # One continuous head: action_bounds is set whatever the agent count.
    with env(ONE) as e:
        assert (e.action_bounds, e.action_continuous) == ((-1.0, 1.0), ((-1.0, 1.0),))
        e.reset()
        acts = np.array([[0.5, -0.5], [0.25, 1.0]], dtype=np.float32)
        out = e.step(acts).observations["continuous"]
        assert bits(out[..., 0]) == bits(acts)
        for bad in [acts.reshape(-1), acts.reshape(2, 2, 1)]:
            with pytest.raises(_native.ActionError):
                e.step(bad)


def test_env_pipelined_send_carries_mixed_actions():
    with env(DICT, n=4, mode="pipelined", chunk_size=2, workers=1) as e:
        e.reset()
        discrete, continuous = mixed_actions(n=2)
        e.send(0, (discrete, continuous))
        out = e.recv().step.observations
        assert np.array_equal(out["discrete"][..., :3], discrete)
        assert bits(out["continuous"][..., :2]) == bits(continuous)


def test_env_async_send_carries_mixed_actions():
    with env(DICT, n=2, mode="async", batch_size=2, workers=1) as e:
        e.reset()
        discrete, continuous = mixed_actions(n=2)
        e.send([0, 1], (discrete, continuous))
        got = e.recv()
        order = np.argsort(got.ids)
        out = got.step.observations
        assert np.array_equal(out["discrete"][order][..., :3], discrete)
        assert bits(out["continuous"][order][..., :2]) == bits(continuous)


# -- the native wire -------------------------------------------------------


def test_native_mixed_wire_refuses_other_forms():
    with env(DICT) as e:
        e.reset()
        discrete, continuous = mixed_actions()
        d, c = discrete.tobytes(), continuous.tobytes()
        with pytest.raises(TypeError, match="tuple"):
            e._native.step(d)
        with pytest.raises(_native.ArgumentError, match="2 items"):
            e._native.step((d, c, c))
        with pytest.raises(TypeError, match="bytes"):
            e._native.step((d, memoryview(c)))
        with pytest.raises(_native.ActionError, match="float32"):
            e._native.step((d, c[:-1]))
        with pytest.raises(_native.ActionError):
            e._native.step((d[:-4], c))
        out = e._native.step((d, c))
        assert np.array_equal(np.frombuffer(out["observations"][1], dtype="<i4").reshape(2, 2, 4)[..., :3], discrete)


def test_native_box_wire_takes_float32_bytes_only():
    with env(BOX) as e:
        e.reset()
        acts = box_actions().tobytes()
        with pytest.raises(TypeError):
            e._native.step((acts, acts))
        e._native.step(acts)


# -- Gymnasium -------------------------------------------------------------

gym = pytest.importorskip("tessera_rl.gym")
spaces = pytest.importorskip("gymnasium.spaces")


@pytest.fixture
def gym_id(monkeypatch):
    """Registers the probe for the Gymnasium adapter with one agent; the
    space is chosen per test with ``space=``."""

    def register(space):
        monkeypatch.setitem(gym._MAKERS, ID, functools.partial(_native._make_action_echo_probe, space=space))
        monkeypatch.setitem(gym._SLOT0, ID, "agents")
        return ID

    return register


def test_gym_box_space_is_float32_box(gym_id):
    v = gym.TesseraVectorEnv(gym_id(BOX), num_envs=2, seed=1)
    s = v.single_action_space
    assert isinstance(s, spaces.Box) and s.shape == (3,) and s.dtype == np.float32
    assert (bits(s.low), bits(s.high)) == (bits(LOW), bits(HIGH))
    assert v.action_space.shape == (2, 3)
    v.close()


def test_gym_mixed_spaces_keep_the_declared_order(gym_id):
    v = gym.TesseraVectorEnv(gym_id(DICT), num_envs=2, seed=1)
    s = v.single_action_space
    assert isinstance(s, spaces.Dict) and list(s.keys()) == ["move", "aim", "flags"]
    assert isinstance(s["move"], spaces.Discrete) and s["move"].n == 3
    assert isinstance(s["aim"], spaces.Box) and s["aim"].shape == (2,)
    assert isinstance(s["flags"], spaces.MultiBinary) and s["flags"].shape == (2,)
    v.close()
    v = gym.TesseraVectorEnv(gym_id(TUPLE), num_envs=2, seed=1)
    kinds = [type(x) for x in v.single_action_space]
    assert kinds == [spaces.Discrete, spaces.Box, spaces.MultiBinary]
    v.close()


@pytest.mark.parametrize("space", [BOX, DICT, TUPLE])
def test_gym_sample_is_accepted_and_echoed(gym_id, space):
    v = gym.TesseraVectorEnv(gym_id(space), num_envs=2, seed=1)
    v.reset()
    v.action_space.seed(3)
    for _ in range(4):
        v.step(v.action_space.sample())
    v.close()


def test_gym_box_clips_per_element_in_float32(gym_id):
    v = gym.TesseraVectorEnv(gym_id(BOX), num_envs=2, seed=1)
    v.reset()
    acts = np.array([[9.0, -1.0, np.inf], [-9.0, 5.0, -np.inf]])
    obs = v.step(acts)[0]
    want = np.clip(acts.astype(np.float32), LOW, HIGH)
    assert bits(obs["continuous"]) == bits(want)
    v.close()


def test_gym_dict_actions_are_read_by_key(gym_id):
    v = gym.TesseraVectorEnv(gym_id(DICT), num_envs=2, seed=1)
    v.reset()
    # Keys in another order than declared: read by key.
    acts = {"flags": np.array([[1, 0], [0, 1]]), "aim": np.array([[0.5, -2.0], [0.25, 0.0]]), "move": np.array([2, 1])}
    obs = v.step(acts)[0]
    assert np.array_equal(obs["discrete"][:, :3], [[2, 1, 0], [1, 0, 1]])
    assert bits(obs["continuous"][:, :2]) == bits([[0.5, -1.0], [0.25, 0.0]])
    v.close()


@pytest.mark.parametrize(
    "bad",
    [
        {"move": np.array([3, 0]), "aim": np.zeros((2, 2)), "flags": np.zeros((2, 2), dtype=int)},
        {"move": np.array([0, 0]), "aim": np.full((2, 2), np.nan), "flags": np.zeros((2, 2), dtype=int)},
        {"move": np.array([0, 0]), "aim": np.zeros((2, 2)), "flags": np.full((2, 2), 2)},
        {"move": np.array([0, 0]), "aim": np.zeros((2, 2))},
        {"move": np.array([0, 0]), "aim": np.zeros((2, 2)), "flags": np.zeros((2, 2), dtype=int), "x": 0},
        {"move": np.array([0.5, 0]), "aim": np.zeros((2, 2)), "flags": np.zeros((2, 2), dtype=int)},
        {"move": np.array([0, 0]), "aim": np.zeros((2, 3)), "flags": np.zeros((2, 2), dtype=int)},
        (np.array([0, 0]), np.zeros((2, 2)), np.zeros((2, 2), dtype=int)),
    ],
)
def test_gym_refuses_bad_dict_actions(gym_id, bad):
    v = gym.TesseraVectorEnv(gym_id(DICT), num_envs=2, seed=1)
    v.reset()
    with pytest.raises(_native.ActionError):
        v.step(bad)
    v.close()


def test_gym_tuple_refuses_wrong_arity(gym_id):
    v = gym.TesseraVectorEnv(gym_id(TUPLE), num_envs=2, seed=1)
    v.reset()
    with pytest.raises(_native.ActionError):
        v.step((np.array([0, 0]), np.zeros((2, 2))))
    v.close()


@pytest.mark.parametrize("space", [BOX, DICT, TUPLE])
def test_gym_single_env_passes_the_env_checker(gym_id, space):
    from gymnasium.utils.env_checker import check_env

    e = gym.TesseraEnv(gym_id(space), seed=1)
    check_env(e, skip_render_check=True)
    e.close()


def test_gym_single_env_takes_one_unbatched_action(gym_id):
    e = gym.TesseraEnv(gym_id(DICT), seed=1)
    e.reset()
    obs = e.step({"move": 2, "aim": np.array([0.5, 0.75]), "flags": np.array([1, 1])})[0]
    assert np.array_equal(obs["discrete"][:3], [2, 1, 1])
    assert bits(obs["continuous"][:2]) == bits([0.5, 0.75])
    e.close()


# -- PettingZoo ------------------------------------------------------------

pz = pytest.importorskip("tessera_rl.pz")


@pytest.fixture
def pz_id(monkeypatch):
    def register(space, declared=("parallel",)):
        monkeypatch.setitem(pz._ENVS, ID, (functools.partial(_native._make_action_echo_probe, space=space), set(declared)))
        return ID

    return register


@pytest.mark.parametrize("space", [BOX, DICT, TUPLE, ONE])
def test_pz_parallel_api_test(pz_id, space):
    from pettingzoo.test import parallel_api_test

    e = pz.parallel_env(pz_id(space), seed=1)
    parallel_api_test(e, num_cycles=20)
    e.close()


@pytest.mark.parametrize("space", [BOX, DICT])
def test_pz_aec_cycle_buffering_api_test(pz_id, space):
    from pettingzoo.test import api_test

    e = pz.aec_env(pz_id(space, ("parallel", "aec")), seed=1)
    api_test(e, num_cycles=20, verbose_progress=False)
    e.close()


def test_pz_box_has_no_action_mask_and_echoes_per_agent(pz_id):
    e = pz.parallel_env(pz_id(BOX), seed=1)
    obs, _ = e.reset()
    assert all("action_mask" not in o for o in obs.values())
    assert all("action_mask" not in e.observation_space(a).spaces for a in e.agents)
    a0, a1 = e.agents
    acts = {a0: np.array([0.5, 1.0, -1.0]), a1: np.array([9.0, -9.0, 0.25])}
    obs = e.step(acts)[0]
    assert bits(obs[a0]["continuous"]) == bits([0.5, 1.0, -1.0])
    assert bits(obs[a1]["continuous"]) == bits([1.0, 0.0, 0.25])
    with pytest.raises(_native.ActionError):
        e.step({a0: np.array([np.nan, 0.0, 0.0]), a1: np.zeros(3)})
    e.close()


@pytest.mark.parametrize("space", MIXED)
def test_pz_mixed_echoes_per_agent(pz_id, space):
    e = pz.parallel_env(pz_id(space), seed=1)
    e.reset()
    a0, a1 = e.agents
    first = {"move": 1, "aim": np.array([0.5, -0.5]), "flags": np.array([0, 1])}
    second = {"move": 2, "aim": np.array([-0.25, 0.25]), "flags": np.array([1, 0])}
    if space == TUPLE:
        first, second = (tuple(first.values()), tuple(second.values()))
    obs = e.step({a0: first, a1: second})[0]
    assert np.array_equal(obs[a0]["discrete"], [1, 0, 1, 0])
    assert np.array_equal(obs[a1]["discrete"], [2, 1, 0, 0])
    assert bits(obs[a1]["continuous"][:2]) == bits([-0.25, 0.25])
    with pytest.raises(_native.ActionError):
        e.step({a0: first, a1: {"move": 3} if space == DICT else (3,)})
    e.close()


def test_pz_one_head_echoes_per_agent(pz_id):
    e = pz.parallel_env(pz_id(ONE), seed=1)
    e.reset()
    a0, a1 = e.agents
    assert e.action_space(a0).shape == (1,)
    obs = e.step({a0: np.array([0.5]), a1: 2.0})[0]
    assert bits([obs[a0]["continuous"][0], obs[a1]["continuous"][0]]) == bits([0.5, 1.0])
    e.close()


# -- discrete-only adapters ------------------------------------------------


@pytest.mark.parametrize("space", [BOX, DICT])
def test_jax_refuses_continuous_heads(space):
    jx = pytest.importorskip("tessera_rl.jax", exc_type=ImportError)
    with env(space) as e, pytest.raises(_native.ArgumentError, match="discrete only"):
        jx.Env(e)


@pytest.mark.parametrize("space", [BOX, DICT])
def test_puffer_refuses_continuous_heads(monkeypatch, space):
    # A stand-in base class: this suite runs without PufferLib installed.
    stub = types.ModuleType("pufferlib")
    stub.PufferEnv = object
    monkeypatch.setitem(sys.modules, "pufferlib", stub)
    monkeypatch.delitem(sys.modules, "tessera_rl.puffer", raising=False)
    puffer = importlib.import_module("tessera_rl.puffer")
    monkeypatch.setattr(puffer, "make", lambda _id, **kw: env(space, n=1))
    monkeypatch.setattr(puffer, "_check_env_id", lambda _id: None)
    try:
        with pytest.raises(_native.ArgumentError, match="continuous"):
            puffer.TesseraPufferEnv(ID, num_envs=1)
    finally:
        sys.modules.pop("tessera_rl.puffer", None)
