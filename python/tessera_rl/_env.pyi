# SPDX-License-Identifier: MIT OR Apache-2.0
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Any, NamedTuple, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt

from tessera_rl import _native
from tessera_rl._archive import Archive
from tessera_rl.search import OnnxOpponents

_Ids: TypeAlias = int | Sequence[int] | npt.NDArray[np.integer[Any]] | range | None

class Step(NamedTuple):
    observations: dict[str, np.ndarray]
    rewards: np.ndarray
    agent_terminated: np.ndarray
    agent_truncated: np.ndarray
    alive: np.ndarray
    episode_terminated: np.ndarray
    episode_truncated: np.ndarray
    masks: np.ndarray | None
    acting: np.ndarray
    slot_generations: np.ndarray

class HalfStep(NamedTuple):
    half: int
    ids: range
    step: Step

class AsyncStep(NamedTuple):
    ids: np.ndarray
    step: Step

class EpisodesReport(TypedDict):
    count: int
    sum_return: float
    sum_length: float
    return_mean: float
    return_m2: float
    aborted: int

class NormalizationReport(TypedDict):
    frozen: bool

class CurriculumReport(TypedDict):
    changed: list[int]

class LeagueBarrierReport(TypedDict):
    submitted: int
    dropped: int
    uniform_fallback: bool

class EpochReport(TypedDict):
    episodes: EpisodesReport
    normalization: NormalizationReport | None
    curriculum: CurriculumReport | None
    league: LeagueBarrierReport | None

class Env:
    mode: str
    num_envs: int
    agents: int
    action_choices: int
    action_bounds: tuple[float, float] | None
    action_nvec: tuple[int, ...]
    action_continuous: tuple[tuple[float, float], ...]
    mask_heads: tuple[tuple[int, tuple[int, ...], int], ...]
    entity_group_heads: int
    turns: str
    policy_groups: tuple[str, ...]
    privileged_state: bool
    outputs: str
    halves: tuple[range, range] | None
    env_id: str | None
    def __init__(self, native: _native.Env, mode: str = "sync", indexed: bool = False) -> None: ...
    def reset(self, seed: int | None = None, ids: _Ids = None) -> Step | list[HalfStep] | AsyncStep | None: ...
    def set_reset_source(self, archive: Archive | None = None, weights: Sequence[int] | None = None) -> None: ...
    def reset_from(self, ids: Sequence[int], entries: Sequence[int]) -> Step | None: ...
    def restore_pool(
        self, snapshot: _native.PoolSnapshot, archive: Archive | None = None
    ) -> Step | list[HalfStep] | None: ...
    def send(self, target: int | _Ids, actions: npt.ArrayLike | tuple[npt.ArrayLike, npt.ArrayLike]) -> None: ...
    def recv(self) -> HalfStep | AsyncStep: ...
    def snapshot_all(self) -> _native.PoolSnapshot: ...
    def restore_all(self, snapshot: _native.PoolSnapshot) -> list[HalfStep] | None: ...
    def restore(self, ids: _Ids, snapshots: Sequence[Any]) -> None: ...
    def step(self, actions: npt.ArrayLike | tuple[npt.ArrayLike, npt.ArrayLike]) -> Step: ...
    def snapshot(self, index: int) -> bytes: ...
    def render(self, ids: _Ids = None) -> np.ndarray: ...
    def scene(self, index: int) -> list[tuple[Any, ...]]: ...
    adaptive_fields: tuple[str, ...]
    def targets(self) -> list[dict[str, int]]: ...
    def set_targets(self, changes: dict[int, dict[str, int]]) -> None: ...
    def epoch_barrier(
        self,
        curriculum: Callable[[EpochReport, list[dict[str, int]]], dict[int, dict[str, int]] | None] | None = None,
    ) -> EpochReport: ...
    def freeze_normalization(self, frozen: bool = True) -> None: ...
    @property
    def canvas(self) -> tuple[int, int] | None: ...
    @property
    def state(self) -> dict[str, np.ndarray] | None: ...
    @property
    def onnx_provenance(self) -> Mapping[str, Mapping[str, Any]] | None: ...
    @property
    def assignment(self) -> np.ndarray | None: ...
    @property
    def heuristic_actions(self) -> np.ndarray | None: ...
    @property
    def terminal_observations(self) -> dict[str, np.ndarray]: ...
    def illegal_actions(self, index: int) -> list[int]: ...
    def state_hash(self, index: int) -> int: ...
    def import_record(self, index: int, record: bytes) -> None: ...
    def encode(self, ids: _Ids = None) -> bytes: ...
    def load(
        self,
        data: bytes,
        ids: _Ids = None,
        max_instances: int | None = None,
        max_decoded_bytes: int | None = None,
    ) -> Step | list[HalfStep] | AsyncStep | None: ...
    def fork(self, src: int, dst: list[int]) -> None: ...
    @property
    def is_poisoned(self) -> bool: ...
    def watch(self) -> _native.WatchHandle: ...
    def close(self) -> None: ...
    def __enter__(self) -> Env: ...
    def __exit__(
        self,
        *exc: type[BaseException] | BaseException | TracebackType | None,
    ) -> None: ...

def native_kwargs(**kwargs: Any) -> dict[str, Any]: ...
def refuse_device(kwargs: dict[str, Any], adapter: str) -> None: ...
def is_stale(array: Any) -> bool: ...
def make(
    env_id: str,
    num_envs: int = 1,
    seed: int = 0,
    outputs: str = "borrowed",
    *,
    device: str | None = None,
    onnx_opponents: OnnxOpponents | None = None,
    **kwargs: Any,
) -> Env: ...
