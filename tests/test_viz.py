from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from traffic_flow.api import build_simulator, load_network
from traffic_flow.viz import plot_network, plot_simulator_state


def test_plot_network_writes_file(tmp_path) -> None:
    network = load_network(source="synthetic", num_nodes=6, extra_edges=3, seed=1)
    output = tmp_path / "network.png"

    result = plot_network(network, output)

    assert result == output
    assert output.exists()
    assert output.stat().st_size > 0


def test_plot_simulator_state_writes_file(tmp_path) -> None:
    network = load_network(source="synthetic", num_nodes=6, extra_edges=3, seed=2)
    simulator = build_simulator(network, num_vehicles=8, seed=2, max_steps=5)
    simulator.reset()
    simulator.step()
    output = tmp_path / "state.png"

    result = plot_simulator_state(simulator, output)

    assert result == output
    assert output.exists()
    assert output.stat().st_size > 0
