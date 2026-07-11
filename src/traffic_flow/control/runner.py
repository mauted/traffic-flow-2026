from __future__ import annotations

from typing import Any

from traffic_flow.control.env import TrafficControlEnv
from traffic_flow.control.policies import PolicyProtocol


def run_episode(
    env: TrafficControlEnv,
    policy: PolicyProtocol,
    *,
    max_steps: int | None = None,
) -> dict[str, Any]:
    observation, info = env.reset()
    policy.reset()

    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False
    step_limit = max_steps if max_steps is not None else env.simulator.max_steps * 2

    while not (terminated or truncated) and steps < step_limit:
        action = policy.act(observation, info)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        steps += 1

    return {
        "steps": steps,
        "total_reward": total_reward,
        "mean_reward": total_reward / max(steps, 1),
        "terminated": terminated,
        "truncated": truncated,
        "vehicles_completed": int(info.get("vehicles_completed", 0)),
        "queued_vehicles": int(info.get("queued_vehicles", 0)),
        "blocked_by_capacity": int(info.get("blocked_by_capacity", 0)),
        "blocked_by_signal": int(info.get("blocked_by_signal", 0)),
        "done_reason": info.get("done_reason"),
    }


def evaluate_policy(
    env: TrafficControlEnv,
    policy: PolicyProtocol,
    *,
    episodes: int = 5,
) -> dict[str, Any]:
    if episodes < 1:
        raise ValueError("episodes must be at least 1.")

    episode_results = [run_episode(env, policy) for _ in range(episodes)]
    total_rewards = [result["total_reward"] for result in episode_results]
    completed = [result["vehicles_completed"] for result in episode_results]
    queued = [result["queued_vehicles"] for result in episode_results]

    return {
        "episodes": episodes,
        "episode_results": episode_results,
        "mean_total_reward": sum(total_rewards) / episodes,
        "mean_vehicles_completed": sum(completed) / episodes,
        "mean_queued_vehicles": sum(queued) / episodes,
    }
