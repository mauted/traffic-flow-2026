from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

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

    figure, axis = plt.subplots(figsize=figsize)
    figure.patch.set_facecolor("#000000")
    axis.set_facecolor("#000000")

    base_segments: list[list[tuple[float, float]]] = []
    heat_segments: list[list[tuple[float, float]]] = []
    heat_values: list[float] = []
    heat_widths: list[float] = []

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
        segment = [(x1, y1), (x2, y2)]
        base_segments.append(segment)
        heat_segments.append(segment)
        heat_values.append(ratio)
        heat_widths.append(1.6 + 4.2 * ratio)

    if base_segments:
        axis.add_collection(
            LineCollection(
                base_segments,
                colors="#6f6f6f",
                linewidths=1.4,
                alpha=0.75,
                zorder=1,
            )
        )

    if heat_segments:
        heat_collection = LineCollection(
            heat_segments,
            cmap="RdYlGn_r",
            norm=Normalize(vmin=0.0, vmax=1.0),
            linewidths=heat_widths,
            alpha=0.95,
            zorder=2,
        )
        heat_collection.set_array(heat_values)
        axis.add_collection(heat_collection)
        colorbar = figure.colorbar(
            heat_collection,
            ax=axis,
            fraction=0.035,
            pad=0.02,
        )
        colorbar.ax.set_facecolor("#000000")
        colorbar.outline.set_edgecolor("#ffffff")
        colorbar.ax.yaxis.set_tick_params(color="#ffffff")
        plt.setp(colorbar.ax.get_yticklabels(), color="#ffffff")
        colorbar.set_label("Congestion", rotation=90, color="#ffffff")
        colorbar.set_ticks([0.0, 0.5, 1.0])
        colorbar.set_ticklabels(["Empty", "Moderate", "Congested"])

    axis.autoscale_view()
    axis.set_title(
        title or network.meta.get("query", "road network"),
        color="#ffffff",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)

    figure.tight_layout()
    figure.savefig(output, dpi=180, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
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
