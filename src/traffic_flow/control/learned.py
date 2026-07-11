from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from traffic_flow.control.env import TrafficControlEnv


def _require_stable_baselines3():
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.base_class import BaseAlgorithm
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Learned-policy training requires the optional RL stack. "
            "Install with `uv sync --extra rl`."
        ) from exc
    return PPO, BaseAlgorithm


@dataclass
class LearnedPhasePolicy:
    model: Any

    def reset(self) -> None:
        return None

    def act(self, observation: np.ndarray, info: dict[str, object]) -> np.ndarray:
        del info
        action, _ = self.model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.int64)


def train_ppo(
    env: TrafficControlEnv,
    *,
    total_timesteps: int = 10_000,
    seed: int = 24,
    learning_rate: float = 3e-4,
    n_steps: int = 256,
    batch_size: int = 64,
    verbose: int = 0,
) -> Any:
    PPO, _ = _require_stable_baselines3()
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        verbose=verbose,
    )
    model.learn(total_timesteps=total_timesteps)
    return model


def make_learned_policy(model: Any) -> LearnedPhasePolicy:
    _, BaseAlgorithm = _require_stable_baselines3()
    if not isinstance(model, BaseAlgorithm):
        raise TypeError("model must be a stable-baselines3 algorithm instance.")
    return LearnedPhasePolicy(model=model)
