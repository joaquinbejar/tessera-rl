# SPDX-License-Identifier: MIT OR Apache-2.0
"""``run(evaluator, hashes=False)`` (#819): the evaluator still gets three
positional arguments, the third ``None``; the engine skips hashing; search
results are the same as with hashes; the default path is unchanged."""

import numpy as np
import pytest

import tessera_rl as t
from tessera_rl.search import Search, SearchGroup

# The Rust golden (crates/tessera-rl-search/tests/mcts.rs), as in test_search.py.
GOLDEN_VISITS = [1, 142, 18, 3, 69, 3, 20]


def root(moves, seed=21):
    env = t.make("tessera/Connect4-v1", seed=seed, auto_reset="disabled", outputs="owned")
    env.reset()
    for c in moves:
        env.step(np.array([[int(c), int(c)]]))
    return env.snapshot(0)


def canned(obs, legal, hashes):
    w = np.stack([1 + ((hashes >> np.uint64(8 * a)) & np.uint64(0xFF)).astype(np.float64) for a in range(7)], axis=1)
    priors = w / w.sum(axis=1, keepdims=True)
    values = ((hashes >> np.uint64(48)) & np.uint64(0xFFFF)).astype(np.float64) / 32767.5 - 1.0
    return priors, values


def from_legal(seen):
    """Priors from the legal mask and a value from the observation, never
    the hashes; records the type of the third argument."""

    def evaluator(*args):
        assert len(args) == 3
        obs, legal, hashes = args
        seen.append(type(hashes))
        n = legal.shape[0]
        priors = np.where(legal, 1.0, 0.5)
        priors = priors / priors.sum(axis=1, keepdims=True)
        values = (obs.reshape(n, -1).sum(axis=1) % 7).astype(np.float64) / 7.0 - 0.5
        return priors, values

    return evaluator


def search(moves="33"):
    s = Search(simulations=256)
    s.set_root(root(moves))
    return s


def test_search_hashes_default_reproduces_the_golden():
    s = search()
    s.run(canned)
    assert s.root_visits().tolist() == GOLDEN_VISITS


def test_search_hashes_false_passes_none_and_gives_the_same_search():
    seen_off, seen_on = [], []
    off, on = search("3333332"), search("3333332")
    off.run(from_legal(seen_off), hashes=False)
    on.run(from_legal(seen_on))
    assert seen_off and set(seen_off) == {type(None)}
    assert seen_on and set(seen_on) == {np.ndarray}
    assert len(seen_off) == len(seen_on)
    assert off.root_visits().tolist() == on.root_visits().tolist()
    assert off.select_action(0.0) == on.select_action(0.0)
    assert off.tree_hash() == on.tree_hash()
    assert off.calls == on.calls == 1


def test_search_hashes_false_then_true_on_one_search():
    seen = []
    s = search()
    s.run(from_legal(seen), hashes=False)
    s.run(from_legal(seen), hashes=True)
    assert type(None) in seen and np.ndarray in seen
    assert s.calls == 2


def test_search_hashes_flag_is_keyword_only():
    s = search()
    with pytest.raises(TypeError):
        s.run(canned, False)


@pytest.mark.parametrize("flag", [1, 0, None, "no", np.bool_(False)])
def test_search_hashes_flag_must_be_a_bool(flag):
    s, g = search(), SearchGroup(1, simulations=64)
    g.set_root(0, root("33"))
    before = (s.tree_hash(), s.calls, g.tree_hash(0), g.calls(0))
    with pytest.raises(TypeError, match="hashes must be a bool"):
        s.run(canned, hashes=flag)
    with pytest.raises(TypeError, match="hashes must be a bool"):
        g.run(canned, hashes=flag)
    assert (s.tree_hash(), s.calls, g.tree_hash(0), g.calls(0)) == before


def test_search_native_hashes_flag_must_be_a_bool():
    s = search()
    before = s.tree_hash()
    with pytest.raises(TypeError, match="hashes must be a bool"):
        s._native.run(lambda *a: None, 1)
    assert (s.tree_hash(), s.calls) == (before, 0)


def test_search_group_hashes_false_passes_none_and_gives_the_same_search():
    seen_off, seen_on = [], []
    groups = []
    for flag, seen in ((False, seen_off), (True, seen_on)):
        g = SearchGroup(2, simulations=64)
        for i, moves in enumerate(("33", "3333332")):
            g.set_root(i, root(moves))
        g.run(from_legal(seen), hashes=flag)
        groups.append(g)
    assert seen_off and set(seen_off) == {type(None)}
    assert seen_on and set(seen_on) == {np.ndarray}
    off, on = groups
    for i in range(2):
        assert off.root_visits(i).tolist() == on.root_visits(i).tolist()
        assert off.tree_hash(i) == on.tree_hash(i)
