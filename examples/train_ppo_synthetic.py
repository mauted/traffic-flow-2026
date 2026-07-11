"""Train a small PPO policy on a synthetic network and evaluate it."""

from __future__ import annotations

from traffic_flow.api import (
    build_simulator,
    evaluate_policy,
    load_network,
    make_env,
    make_fixed_time_policy,
    make_learned_policy,
    train_ppo,
)


def main() -> None:
    network = load_network(source="synthetic", num_nodes=8, extra_edges=6, seed=24)
    simulator = build_simulator(network, num_vehicles=30, seed=24, max_steps=80)
    env = make_env(simulator, time_ratio=2)

    model = train_ppo(env, total_timesteps=4_000, seed=24)
    learned_policy = make_learned_policy(model)
    fixed_policy = make_fixed_time_policy(env, hold_steps=4)

    learned_summary = evaluate_policy(env, learned_policy, episodes=3)
    fixed_summary = evaluate_policy(env, fixed_policy, episodes=3)

    print(f"ppo_reward={learned_summary['mean_total_reward']:.2f}")
    print(f"fixed_reward={fixed_summary['mean_total_reward']:.2f}")
    print(f"ppo_completed={learned_summary['mean_vehicles_completed']:.1f}")
    print(f"fixed_completed={fixed_summary['mean_vehicles_completed']:.1f}")


if __name__ == "__main__":
    main()
