from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Protocol

import numpy as np

from traffic_flow.control.env import TrafficControlEnv


class PolicyProtocol(Protocol):
    def reset(self) -> None:
        ...

    def act(self, observation: np.ndarray, info: dict[str, object]) -> np.ndarray:
        ...


@dataclass
class RandomPhasePolicy:
    env: TrafficControlEnv
    seed: int = 24
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def reset(self) -> None:
        self._rng.seed(self.seed)

    def act(self, observation: np.ndarray, info: dict[str, object]) -> np.ndarray:
        del observation, info
        return np.asarray(
            [self._rng.randrange(max(phase_count, 1)) for phase_count in self.env.phase_sizes],
            dtype=np.int64,
        )


@dataclass
class FixedTimePolicy:
    env: TrafficControlEnv
    hold_steps: int = 5
    offset: int = 0
    _step_count: int = field(default=0, init=False, repr=False)

    def reset(self) -> None:
        self._step_count = 0

    def act(self, observation: np.ndarray, info: dict[str, object]) -> np.ndarray:
        del observation, info
        phase_values: list[int] = []
        phase_block = self._step_count // max(self.hold_steps, 1)
        for index, phase_count in enumerate(self.env.phase_sizes):
            phase_values.append((phase_block + self.offset + index) % max(phase_count, 1))
        self._step_count += 1
        return np.asarray(phase_values, dtype=np.int64)


def make_random_policy(env: TrafficControlEnv, *, seed: int = 24) -> RandomPhasePolicy:
    return RandomPhasePolicy(env=env, seed=seed)


def make_fixed_time_policy(
    env: TrafficControlEnv,
    *,
    hold_steps: int = 5,
    offset: int = 0,
) -> FixedTimePolicy:
    return FixedTimePolicy(env=env, hold_steps=hold_steps, offset=offset)
