from __future__ import annotations

import argparse
from pathlib import Path

from traffic_flow.api import (
    build_simulator,
    evaluate_policy,
    load_city,
    load_network,
    make_env,
    make_fixed_time_policy,
    make_learned_policy,
    make_random_policy,
    plot_simulator_state,
    record_simulation_gif,
    train_ppo,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="traffic-flow")
    subparsers = parser.add_subparsers(dest="command", required=True)

    simulate = subparsers.add_parser("simulate", help="Run a traffic simulation.")
    _add_network_source_args(simulate)
    simulate.add_argument(
        "--plot",
        type=Path,
        help="Save a congestion-colored geo plot of the final simulation state.",
    )
    simulate.add_argument("--gif", type=Path, help="Save an animated GIF of the simulation.")
    simulate.add_argument(
        "--frames-dir",
        type=Path,
        help="Directory for intermediate PNG frames when creating a GIF.",
    )
    simulate.add_argument("--frame-stride", type=int, default=5)
    simulate.add_argument("--gif-duration-ms", type=int, default=200)
    simulate.add_argument(
        "--keep-frames",
        action="store_true",
        help="Keep PNG frames after GIF creation.",
    )
    simulate.set_defaults(vehicles=120, steps=200)

    control = subparsers.add_parser("control", help="Run baseline signal-control policies.")
    _add_network_source_args(control)
    control.add_argument(
        "--policy",
        choices=["fixed", "random"],
        default="fixed",
        help="Baseline signal policy to evaluate.",
    )
    control.add_argument("--episodes", type=int, default=3)
    control.add_argument("--hold-steps", type=int, default=5)
    control.add_argument("--time-ratio", type=int, default=1)

    train = subparsers.add_parser("train", help="Train a PPO signal-control policy.")
    _add_network_source_args(train)
    train.add_argument("--timesteps", type=int, default=5_000)
    train.add_argument("--episodes", type=int, default=3)
    train.add_argument("--time-ratio", type=int, default=1)
    train.add_argument("--save", type=Path, help="Optional path to save the trained model.")
    return parser


def _add_network_source_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--city", help="Resolvable city or neighborhood query.")
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="Use the synthetic debug network instead of OSM.",
    )
    parser.add_argument("--vehicles", type=int, default=80)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument(
        "--mode",
        choices=["auto", "full", "downtown", "sample"],
        default="auto",
    )
    parser.add_argument("--max-nodes", type=int, default=2_000)
    return parser


def _load_network_from_args(args: argparse.Namespace):
    if args.synthetic:
        return load_network(
            source="synthetic",
            num_nodes=12,
            extra_edges=10,
            seed=args.seed,
        )
    return load_city(
        args.city,
        mode=args.mode,
        max_nodes=args.max_nodes,
    )


def _build_simulator_from_args(args: argparse.Namespace):
    network = _load_network_from_args(args)
    simulator = build_simulator(
        network,
        num_vehicles=args.vehicles,
        seed=args.seed,
        max_steps=args.steps,
    )
    return network, simulator


def _run_simulation(args: argparse.Namespace) -> int:
    network, simulator = _build_simulator_from_args(args)

    if args.gif:
        gif_path = record_simulation_gif(
            simulator,
            args.gif,
            frame_dir=args.frames_dir,
            stride=args.frame_stride,
            duration_ms=args.gif_duration_ms,
            keep_frames=args.keep_frames,
        )
    else:
        simulator.reset()
        while not simulator.done():
            simulator.step()
        if args.plot:
            plot_simulator_state(simulator, args.plot)

    metrics = simulator.metrics()
    print(f"query: {network.meta.get('query')}")
    print(f"mode_used: {network.meta.get('mode_used')}")
    print(f"nodes: {network.node_count}")
    print(f"edges: {network.edge_count}")
    print(f"vehicles_completed: {metrics['vehicles_completed']}")
    print(f"vehicles_active: {metrics['vehicles_active']}")
    print(f"last_congestion: {metrics['last_congestion']}")
    if args.plot and not args.gif:
        print(f"plot: {args.plot}")
    if args.gif:
        print(f"gif: {gif_path}")
    return 0


def _run_control(args: argparse.Namespace) -> int:
    network, simulator = _build_simulator_from_args(args)
    env = make_env(simulator, time_ratio=args.time_ratio)

    if args.policy == "random":
        policy = make_random_policy(env, seed=args.seed)
    else:
        policy = make_fixed_time_policy(env, hold_steps=args.hold_steps)

    summary = evaluate_policy(env, policy, episodes=args.episodes)

    print(f"query: {network.meta.get('query')}")
    print(f"policy: {args.policy}")
    print(f"episodes: {summary['episodes']}")
    print(f"mean_total_reward: {summary['mean_total_reward']:.2f}")
    print(f"mean_vehicles_completed: {summary['mean_vehicles_completed']:.2f}")
    print(f"mean_queued_vehicles: {summary['mean_queued_vehicles']:.2f}")
    return 0


def _run_train(args: argparse.Namespace) -> int:
    network, simulator = _build_simulator_from_args(args)
    env = make_env(simulator, time_ratio=args.time_ratio)

    model = train_ppo(env, total_timesteps=args.timesteps, seed=args.seed)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.save))

    policy = make_learned_policy(model)
    summary = evaluate_policy(env, policy, episodes=args.episodes)

    print(f"query: {network.meta.get('query')}")
    print(f"policy: ppo")
    print(f"timesteps: {args.timesteps}")
    print(f"episodes: {summary['episodes']}")
    print(f"mean_total_reward: {summary['mean_total_reward']:.2f}")
    print(f"mean_vehicles_completed: {summary['mean_vehicles_completed']:.2f}")
    print(f"mean_queued_vehicles: {summary['mean_queued_vehicles']:.2f}")
    if args.save:
        print(f"model: {args.save}")
    return 0


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "simulate":
        return _run_simulation(args)
    if args.command == "control":
        return _run_control(args)
    if args.command == "train":
        return _run_train(args)
    parser.error(f"Unhandled command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
