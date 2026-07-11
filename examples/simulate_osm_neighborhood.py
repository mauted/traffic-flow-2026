"""Simulate traffic on a real OSM neighborhood extract and save a geo plot."""

from __future__ import annotations

from pathlib import Path

from traffic_flow.api import build_simulator, load_city
from traffic_flow.viz import plot_simulator_state


def main() -> None:
    city = "Fenway, Boston, Massachusetts, USA"
    output = Path("outputs/fenway_state.png")

    network = load_city(city, mode="downtown", max_nodes=500)
    simulator = build_simulator(
        network,
        num_vehicles=120,
        seed=24,
        max_steps=250,
    )

    simulator.reset()
    while not simulator.done():
        simulator.step()

    plot_simulator_state(simulator, output)
    metrics = simulator.metrics()

    print(f"city: {city}")
    print(f"mode_used: {network.meta.get('mode_used')}")
    print(f"nodes: {network.node_count}")
    print(f"edges: {network.edge_count}")
    print(f"vehicles_completed: {metrics['vehicles_completed']}")
    print(f"queued_vehicles: {metrics['queued_vehicles']}")
    print(f"plot: {output}")


if __name__ == "__main__":
    main()
