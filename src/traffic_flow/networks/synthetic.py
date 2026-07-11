from __future__ import annotations

import math
import random

import networkx as nx

from traffic_flow.networks.base import RoadNetwork


def _edge_capacity(length_m: float, lanes: int) -> int:
    storage_per_lane = max(int(length_m // 7.5), 1)
    return max(storage_per_lane * lanes, 1)


class SyntheticNetwork:
    @staticmethod
    def from_params(
        num_nodes: int,
        extra_edges: int,
        *,
        seed: int = 24,
    ) -> RoadNetwork:
        if num_nodes < 3:
            raise ValueError("Synthetic networks require at least 3 nodes.")

        rng = random.Random(seed)
        graph = nx.MultiDiGraph()

        for index in range(num_nodes):
            angle = (2 * math.pi * index) / num_nodes
            graph.add_node(
                str(index),
                x=round(math.cos(angle) * 1000.0, 3),
                y=round(math.sin(angle) * 1000.0, 3),
            )

        edge_index = 0
        for index in range(num_nodes):
            neighbor = (index + 1) % num_nodes
            for u, v in ((index, neighbor), (neighbor, index)):
                length_m = rng.randint(80, 220)
                lanes = 1 + (1 if edge_index % 4 == 0 else 0)
                speed_mps = rng.uniform(8.0, 18.0)
                graph.add_edge(
                    str(u),
                    str(v),
                    edge_id=f"synthetic-{edge_index}",
                    length_m=float(length_m),
                    free_flow_speed_mps=float(speed_mps),
                    travel_time_s=max(length_m / speed_mps, 1.0),
                    lanes=lanes,
                    capacity=_edge_capacity(length_m, lanes),
                    source="synthetic",
                )
                edge_index += 1

        added_pairs: set[tuple[int, int]] = set()
        attempts = 0
        while len(added_pairs) < extra_edges and attempts < extra_edges * 20:
            u, v = rng.sample(range(num_nodes), 2)
            attempts += 1
            if abs(u - v) in {0, 1, num_nodes - 1}:
                continue
            if (u, v) in added_pairs:
                continue
            added_pairs.add((u, v))
            length_m = rng.randint(120, 350)
            lanes = rng.choice([1, 1, 2])
            speed_mps = rng.uniform(10.0, 20.0)
            graph.add_edge(
                str(u),
                str(v),
                edge_id=f"synthetic-{edge_index}",
                length_m=float(length_m),
                free_flow_speed_mps=float(speed_mps),
                travel_time_s=max(length_m / speed_mps, 1.0),
                lanes=lanes,
                capacity=_edge_capacity(length_m, lanes),
                source="synthetic",
            )
            edge_index += 1

        graph.graph["meta_json"] = (
            '{"source": "synthetic", "query": "synthetic", "mode_used": "synthetic"}'
        )

        network = RoadNetwork.from_graph(
            graph,
            meta={
                "source": "synthetic",
                "query": "synthetic",
                "mode_requested": "synthetic",
                "mode_used": "synthetic",
                "seed": seed,
            },
        )
        return network


def load_synthetic_network(
    *,
    num_nodes: int = 12,
    extra_edges: int = 10,
    seed: int = 24,
) -> RoadNetwork:
    return SyntheticNetwork.from_params(
        num_nodes=num_nodes,
        extra_edges=extra_edges,
        seed=seed,
    )
