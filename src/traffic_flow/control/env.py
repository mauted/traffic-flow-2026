from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ModuleNotFoundError as exc:  # pragma: no cover - exercised in integration only
    gym = None
    spaces = None
    _GYMNASIUM_IMPORT_ERROR = exc
else:
    _GYMNASIUM_IMPORT_ERROR = None

from traffic_flow.sim.discrete import DiscreteSimulator


@dataclass(frozen=True, slots=True)
class SignalSpace:
    node_id: str
    phase_count: int


class TrafficControlEnv(gym.Env if gym is not None else object):
    def __init__(
        self,
        simulator: DiscreteSimulator,
        *,
        time_ratio: int = 1,
        reward_weights: dict[str, float] | None = None,
    ) -> None:
        if gym is None or spaces is None:
            raise ModuleNotFoundError(
                "make_env() requires gymnasium. Run `uv sync` to install project dependencies."
            ) from _GYMNASIUM_IMPORT_ERROR

        super().__init__()
        self.simulator = simulator
        self.time_ratio = max(time_ratio, 1)
        self.signal_nodes = [intersection.node_id for intersection in simulator.signal_nodes]
        self.signal_spaces = [
            SignalSpace(
                node_id=intersection.node_id,
                phase_count=max(len(intersection.incoming_edge_ids), 1),
            )
            for intersection in simulator.signal_nodes
        ]
        self.phase_sizes = [signal.phase_count for signal in self.signal_spaces]
        self.reward_weights = {
            "queued_vehicles": 1.0,
            "blocked_by_capacity": 2.0,
            "blocked_by_signal": 0.25,
        }
        if reward_weights:
            self.reward_weights.update(reward_weights)

        phase_sizes = self.phase_sizes or [1]

        self.action_space = spaces.MultiDiscrete(np.array(phase_sizes, dtype=np.int64))
        signal_count = len(self.signal_nodes)
        high = np.asarray(
            [float(simulator.num_vehicles)] * signal_count
            + [1.0] * signal_count
            + [
                float(simulator.num_vehicles),
                float(simulator.num_vehicles),
                float(simulator.num_vehicles),
            ],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=0.0,
            high=high,
            shape=high.shape,
            dtype=np.float32,
        )

    def observation_layout(self) -> list[str]:
        return (
            [f"queue:{node_id}" for node_id in self.signal_nodes]
            + [f"density:{node_id}" for node_id in self.signal_nodes]
            + ["queued_vehicles", "vehicles_active", "vehicles_completed"]
        )

    def signal_metadata(self) -> list[dict[str, int | str]]:
        return [
            {"node_id": signal.node_id, "phase_count": signal.phase_count}
            for signal in self.signal_spaces
        ]

    def decode_action(self, action: np.ndarray | list[int] | tuple[int, ...]) -> dict[str, int]:
        actions: dict[str, int] = {}
        action_values = list(np.asarray(action, dtype=np.int64).flatten())
        for node_id, value, phase_count in zip(
            self.signal_nodes,
            action_values,
            self.phase_sizes,
        ):
            actions[node_id] = int(value) % max(phase_count, 1)
        return actions

    def sample_action_dict(self) -> dict[str, int]:
        return self.decode_action(self.action_space.sample())

    def _flatten_observation(self, observation: dict[str, Any]) -> np.ndarray:
        queue_values = [
            float(observation["queues"].get(node_id, 0)) for node_id in self.signal_nodes
        ]
        density_values = [
            float(observation["densities"].get(node_id, 0.0))
            for node_id in self.signal_nodes
        ]
        queue_values.extend(density_values)
        queue_values.extend(
            [
                float(observation["queued_vehicles"]),
                float(observation["vehicles_active"]),
                float(observation["vehicles_completed"]),
            ]
        )
        return np.asarray(queue_values, dtype=np.float32)

    def _build_info(self) -> dict[str, Any]:
        info = self.simulator.metrics()
        info["signal_nodes"] = list(self.signal_nodes)
        info["signal_metadata"] = self.signal_metadata()
        info["observation_layout"] = self.observation_layout()
        info["reward_weights"] = dict(self.reward_weights)
        return info

    def _compute_reward(self) -> float:
        metrics = self.simulator.metrics()
        return -(
            self.reward_weights["queued_vehicles"] * float(metrics["queued_vehicles"])
            + self.reward_weights["blocked_by_capacity"] * float(metrics["blocked_by_capacity"])
            + self.reward_weights["blocked_by_signal"] * float(metrics["blocked_by_signal"])
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        observation = self.simulator.reset()
        return self._flatten_observation(observation), self._build_info()

    def step(
        self,
        action: np.ndarray | list[int],
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        actions = self.decode_action(action)

        for _ in range(self.time_ratio):
            if self.simulator.done():
                break
            self.simulator.step(actions or None)

        observation = self.simulator.observe()
        truncated = self.simulator.time_limit_reached()
        terminated = self.simulator.is_drained() and not truncated
        reward = self._compute_reward()
        info = self._build_info()
        return self._flatten_observation(observation), reward, terminated, truncated, info
