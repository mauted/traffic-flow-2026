from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from traffic_flow.api import build_simulator, load_network, record_simulation_gif


def test_record_simulation_gif(tmp_path) -> None:
    network = load_network(source="synthetic", num_nodes=6, extra_edges=3, seed=3)
    simulator = build_simulator(network, num_vehicles=6, seed=3, max_steps=4)
    gif_path = tmp_path / "simulation.gif"

    result = record_simulation_gif(
        simulator,
        gif_path,
        stride=1,
        duration_ms=100,
    )

    assert result == gif_path
    assert gif_path.exists()
    assert gif_path.stat().st_size > 0


def test_train_ppo_requires_optional_dependency() -> None:
    pytest = __import__("pytest")
    from traffic_flow.api import build_simulator, load_network, make_env, train_ppo

    sb3 = pytest.importorskip("stable_baselines3")

    network = load_network(source="synthetic", num_nodes=6, extra_edges=3, seed=5)
    simulator = build_simulator(network, num_vehicles=8, seed=5, max_steps=10)
    env = make_env(simulator)
    model = train_ppo(env, total_timesteps=256, seed=5)
    assert model is not None
    assert sb3.PPO is not None
