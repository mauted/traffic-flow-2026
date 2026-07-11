from __future__ import annotations

import networkx as nx

from traffic_flow.api import build_simulator, load_network


def test_synthetic_network_and_simulator_smoke() -> None:
    network = load_network(source="synthetic", num_nodes=8, extra_edges=5, seed=7)
    simulator = build_simulator(network, num_vehicles=16, seed=7, max_steps=25)

    observation = simulator.reset()
    assert observation["vehicles_active"] <= 16
    assert network.node_count == 8
    assert network.edge_count >= 16

    for _ in range(5):
        simulator.step()

    metrics = simulator.metrics()
    assert metrics["time"] == 5
    assert metrics["vehicles_completed"] >= 0


def test_graphml_round_trip(tmp_path) -> None:
    network = load_network(source="synthetic", num_nodes=6, extra_edges=3, seed=11)
    graphml_path = tmp_path / "network.graphml"
    nx.write_graphml(network.to_graph(), graphml_path)

    restored = load_network(source="graphml", path=graphml_path)

    assert restored.node_count == network.node_count
    assert restored.edge_count == network.edge_count
    assert restored.meta["source"] == "synthetic"
    assert str(graphml_path) in restored.meta["cache_path"]
