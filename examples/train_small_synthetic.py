"""Compare baseline control policies on a small synthetic network."""

from __future__ import annotations

from traffic_flow.api import (
    build_simulator,
    evaluate_policy,
    load_network,
    make_env,
    make_fixed_time_policy,
    make_random_policy,
)


def main() -> None:
    network = load_network(source="synthetic", num_nodes=10, extra_edges=8, seed=24)
    simulator = build_simulator(network, num_vehicles=50, seed=24, max_steps=100)
    env = make_env(simulator, time_ratio=2)

    policies = {
        "fixed": make_fixed_time_policy(env, hold_steps=4),
        "random": make_random_policy(env, seed=42),
    }

    print("policy,mean_reward,mean_completed,mean_queued")
    for name, policy in policies.items():
        summary = evaluate_policy(env, policy, episodes=5)
        print(
            f"{name},"
            f"{summary['mean_total_reward']:.2f},"
            f"{summary['mean_vehicles_completed']:.1f},"
            f"{summary['mean_queued_vehicles']:.1f}"
        )


if __name__ == "__main__":
    main()
