from __future__ import annotations

import pytest

pytest.importorskip("gymnasium")

from traffic_flow.api import (
    build_simulator,
    load_network,
    make_env,
    make_fixed_time_policy,
    make_random_policy,
)


def test_make_env_smoke() -> None:
    network = load_network(source="synthetic", num_nodes=7, extra_edges=4, seed=5)
    simulator = build_simulator(network, num_vehicles=10, seed=5, max_steps=20)
    env = make_env(simulator)

    observation, info = env.reset()
    action = env.action_space.sample()
    next_observation, reward, terminated, truncated, next_info = env.step(action)

    assert observation.shape == next_observation.shape
    assert isinstance(float(reward), float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info["node_count"] == next_info["node_count"]
    assert "observation_layout" in info
    assert len(info["signal_nodes"]) == len(info["signal_metadata"])


def test_env_time_limit_is_truncation() -> None:
    network = load_network(source="synthetic", num_nodes=7, extra_edges=4, seed=5)
    simulator = build_simulator(network, num_vehicles=8, seed=5, max_steps=1)
    env = make_env(simulator)

    env.reset()
    _, _, terminated, truncated, info = env.step(env.action_space.sample())

    assert terminated is False
    assert truncated is True
    assert info["done_reason"] == "time_limit"


def test_baseline_policies_emit_valid_actions() -> None:
    network = load_network(source="synthetic", num_nodes=7, extra_edges=4, seed=5)
    simulator = build_simulator(network, num_vehicles=10, seed=5, max_steps=20)
    env = make_env(simulator)
    observation, info = env.reset()

    random_policy = make_random_policy(env, seed=11)
    fixed_policy = make_fixed_time_policy(env, hold_steps=2)

    random_action = random_policy.act(observation, info)
    fixed_action_one = fixed_policy.act(observation, info)
    fixed_action_two = fixed_policy.act(observation, info)
    fixed_action_three = fixed_policy.act(observation, info)

    assert env.action_space.contains(random_action)
    assert env.action_space.contains(fixed_action_one)
    assert env.action_space.contains(fixed_action_two)
    assert env.action_space.contains(fixed_action_three)
    assert (fixed_action_one == fixed_action_two).all()
