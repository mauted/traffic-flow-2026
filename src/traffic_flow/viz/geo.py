from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt

from traffic_flow.networks.base import RoadNetwork
from traffic_flow.sim.discrete import DiscreteSimulator


def _occupancy_ratio(occupancy: int, capacity: int) -> float:
    if capacity <= 0:
        return 0.0
    return max(min(occupancy / capacity, 1.0), 0.0)


def plot_network(
    network: RoadNetwork,
    output_path: str | Path,
    *,
    edge_occupancy: Mapping[str, int] | None = None,
    edge_capacity: Mapping[str, int] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (10, 10),
) -> Path:
    graph = network.to_graph()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if edge_capacity is None:
        edge_capacity = {edge.id: max(edge.capacity, 1) for edge in network.edges}
    if edge_occupancy is None:
        edge_occupancy = {edge.id: 0 for edge in network.edges}

    plt.figure(figsize=figsize)
    for edge in network.edges:
        if edge.u not in graph.nodes or edge.v not in graph.nodes:
            continue

        x1 = graph.nodes[edge.u]["x"]
        y1 = graph.nodes[edge.u]["y"]
        x2 = graph.nodes[edge.v]["x"]
        y2 = graph.nodes[edge.v]["y"]
        ratio = _occupancy_ratio(
            int(edge_occupancy.get(edge.id, 0)),
            int(edge_capacity.get(edge.id, 1)),
        )
        color = plt.cm.RdYlGn(1.0 - ratio)
        linewidth = 0.6 + 2.0 * ratio
        plt.plot([x1, x2], [y1, y2], color=color, linewidth=linewidth, alpha=0.9)

    plt.title(title or network.meta.get("query", "road network"))
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(output)
    plt.close()
    return output


def plot_simulator_state(
    simulator: DiscreteSimulator,
    output_path: str | Path,
    *,
    title: str | None = None,
    figsize: tuple[float, float] = (10, 10),
) -> Path:
    metrics = simulator.metrics()
    default_title = (
        f"{simulator.network.meta.get('query', 'simulation')} | "
        f"t={metrics['time']} | active={metrics['vehicles_active']} | "
        f"queued={metrics['queued_vehicles']}"
    )
    return plot_network(
        simulator.network,
        output_path,
        edge_occupancy=simulator.edge_occupancy,
        edge_capacity=simulator.edge_storage_capacity,
        title=title or default_title,
        figsize=figsize,
    )
