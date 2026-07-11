from __future__ import annotations

from pathlib import Path
from typing import Any

from traffic_flow.control.env import TrafficControlEnv
from traffic_flow.control.learned import LearnedPhasePolicy, make_learned_policy, train_ppo
from traffic_flow.control.policies import (
    FixedTimePolicy,
    PolicyProtocol,
    RandomPhasePolicy,
    make_fixed_time_policy as _make_fixed_time_policy,
    make_random_policy as _make_random_policy,
)
from traffic_flow.control.runner import evaluate_policy, run_episode
from traffic_flow.networks.base import RoadNetwork
from traffic_flow.networks.osm import load_bbox, load_city as _load_city, load_graphml
from traffic_flow.networks.synthetic import load_synthetic_network
from traffic_flow.sim.discrete import DiscreteSimulator
from traffic_flow.viz.animation import record_simulation_frames, record_simulation_gif
from traffic_flow.viz.geo import plot_network, plot_simulator_state


def load_city(city_name: str, **kwargs: Any) -> RoadNetwork:
    return _load_city(city_name, **kwargs)


def load_network(source: str, **kwargs: Any) -> RoadNetwork:
    normalized = source.lower()
    if normalized == "synthetic":
        return load_synthetic_network(**kwargs)
    if normalized == "graphml":
        path = kwargs.get("path")
        if not path:
            raise ValueError("load_network(source='graphml') requires `path=`.")
        return load_graphml(Path(path))
    if normalized == "bbox":
        bbox = kwargs.get("bbox")
        if bbox is None:
            raise ValueError("load_network(source='bbox') requires `bbox=`.")
        return load_bbox(bbox, **{key: value for key, value in kwargs.items() if key != "bbox"})
    raise ValueError(f"Unsupported network source: {source!r}")


def build_simulator(
    network: RoadNetwork,
    *,
    backend: str = "discrete",
    **kwargs: Any,
) -> DiscreteSimulator:
    if backend != "discrete":
        raise ValueError(
            f"Unsupported backend {backend!r}. Only the discrete MVP backend is available."
        )
    return DiscreteSimulator(network, **kwargs)


def make_env(simulator: DiscreteSimulator, **kwargs: Any) -> TrafficControlEnv:
    return TrafficControlEnv(simulator, **kwargs)


def make_random_policy(
    env: TrafficControlEnv,
    *,
    seed: int = 24,
) -> RandomPhasePolicy:
    return _make_random_policy(env, seed=seed)


def make_fixed_time_policy(
    env: TrafficControlEnv,
    *,
    hold_steps: int = 5,
    offset: int = 0,
) -> FixedTimePolicy:
    return _make_fixed_time_policy(env, hold_steps=hold_steps, offset=offset)
