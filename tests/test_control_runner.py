from __future__ import annotations

import pytest

pytest.importorskip("gymnasium")

from traffic_flow.api import (
    build_simulator,
    evaluate_policy,
    load_network,
    make_env,
    make_fixed_time_policy,
    make_random_policy,
    run_episode,
)


def test_run_episode_returns_summary() -> None:
    network = load_network(source="synthetic", num_nodes=8, extra_edges=4, seed=3)
    simulator = build_simulator(network, num_vehicles=12, seed=3, max_steps=15)
    env = make_env(simulator)
    policy = make_fixed_time_policy(env, hold_steps=2)

    result = run_episode(env, policy)

    assert result["steps"] >= 1
    assert "total_reward" in result
    assert result["done_reason"] in {"drained", "time_limit", None}


def test_evaluate_policy_aggregates_episodes() -> None:
    network = load_network(source="synthetic", num_nodes=8, extra_edges=4, seed=4)
    simulator = build_simulator(network, num_vehicles=10, seed=4, max_steps=10)
    env = make_env(simulator)
    policy = make_random_policy(env, seed=9)

    summary = evaluate_policy(env, policy, episodes=2)

    assert summary["episodes"] == 2
    assert len(summary["episode_results"]) == 2
    assert summary["mean_total_reward"] <= 0.0


def test_evaluate_policy_requires_positive_episode_count() -> None:
    network = load_network(source="synthetic", num_nodes=6, extra_edges=3, seed=1)
    simulator = build_simulator(network, num_vehicles=6, seed=1, max_steps=5)
    env = make_env(simulator)
    policy = make_fixed_time_policy(env)

    with pytest.raises(ValueError, match="episodes must be at least 1"):
        evaluate_policy(env, policy, episodes=0)
