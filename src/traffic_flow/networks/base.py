from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

import networkx as nx


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _graphml_attrs(mapping: dict[str, Any]) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    for key, value in mapping.items():
        normalized = _json_ready(value)
        if normalized is None:
            continue
        attrs[key] = normalized
    return attrs


@dataclass(frozen=True, slots=True)
class RoadNode:
    id: str
    x: float
    y: float
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RoadEdge:
    id: str
    u: str
    v: str
    key: int = 0
    length_m: float = 1.0
    free_flow_speed_mps: float = 13.4
    travel_time_s: float = 1.0
    lanes: int = 1
    capacity: int = 1
    is_signalized: bool = False
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Intersection:
    node_id: str
    incoming_edge_ids: tuple[str, ...]
    outgoing_edge_ids: tuple[str, ...]
    signalizable: bool


@dataclass(frozen=True, slots=True)
class RoadNetwork:
    nodes: tuple[RoadNode, ...]
    edges: tuple[RoadEdge, ...]
    intersections: tuple[Intersection, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @classmethod
    def from_graph(
        cls,
        graph: nx.MultiDiGraph | nx.DiGraph,
        *,
        meta: dict[str, Any] | None = None,
    ) -> "RoadNetwork":
        if not isinstance(graph, nx.MultiDiGraph):
            normalized = nx.MultiDiGraph()
            normalized.add_nodes_from(graph.nodes(data=True))
            for u, v, data in graph.edges(data=True):
                normalized.add_edge(u, v, **data)
            normalized.graph.update(graph.graph)
            graph = normalized

        graph_meta: dict[str, Any] = {}
        meta_json = graph.graph.get("meta_json")
        if isinstance(meta_json, str):
            try:
                graph_meta = json.loads(meta_json)
            except json.JSONDecodeError:
                graph_meta = {}

        nodes = tuple(
            RoadNode(
                id=str(node_id),
                x=_safe_float(data.get("x")),
                y=_safe_float(data.get("y")),
                attrs={
                    key: value
                    for key, value in data.items()
                    if key not in {"x", "y"}
                },
            )
            for node_id, data in sorted(graph.nodes(data=True), key=lambda item: str(item[0]))
        )

        edges: list[RoadEdge] = []
        incoming: dict[str, list[str]] = {node.id: [] for node in nodes}
        outgoing: dict[str, list[str]] = {node.id: [] for node in nodes}

        sorted_edges = sorted(
            graph.edges(keys=True, data=True),
            key=lambda item: (str(item[0]), str(item[1]), str(item[2])),
        )
        for u, v, key, data in sorted_edges:
            edge_id = str(data.get("edge_id") or f"{u}->{v}#{key}")
            travel_time_s = _safe_float(
                data.get("travel_time_s"),
                default=max(_safe_float(data.get("length_m"), 1.0) / max(_safe_float(data.get("free_flow_speed_mps"), 13.4), 0.1), 1.0),
            )
            edge = RoadEdge(
                id=edge_id,
                u=str(u),
                v=str(v),
                key=_safe_int(key, 0),
                length_m=max(_safe_float(data.get("length_m", data.get("length")), 1.0), 1.0),
                free_flow_speed_mps=max(
                    _safe_float(data.get("free_flow_speed_mps"), 13.4),
                    0.1,
                ),
                travel_time_s=max(travel_time_s, 1.0),
                lanes=max(_safe_int(data.get("lanes"), 1), 1),
                capacity=max(_safe_int(data.get("capacity"), 1), 1),
                is_signalized=bool(data.get("is_signalized", False)),
                attrs={
                    attr_key: attr_value
                    for attr_key, attr_value in data.items()
                    if attr_key
                    not in {
                        "edge_id",
                        "length",
                        "length_m",
                        "free_flow_speed_mps",
                        "travel_time_s",
                        "lanes",
                        "capacity",
                        "is_signalized",
                    }
                },
            )
            edges.append(edge)
            outgoing[edge.u].append(edge.id)
            incoming[edge.v].append(edge.id)

        intersections = tuple(
            Intersection(
                node_id=node.id,
                incoming_edge_ids=tuple(incoming[node.id]),
                outgoing_edge_ids=tuple(outgoing[node.id]),
                signalizable=len(incoming[node.id]) >= 2
                and len(incoming[node.id]) + len(outgoing[node.id]) >= 3,
            )
            for node in nodes
        )

        merged_meta = {**graph_meta, **(meta or {})}
        merged_meta.setdefault("node_count", len(nodes))
        merged_meta.setdefault("edge_count", len(edges))

        return cls(
            nodes=nodes,
            edges=tuple(edges),
            intersections=intersections,
            meta=merged_meta,
        )

    def to_graph(self) -> nx.MultiDiGraph:
        graph = nx.MultiDiGraph()
        graph.graph["meta_json"] = json.dumps(_json_ready(self.meta), sort_keys=True)

        for node in self.nodes:
            graph.add_node(
                node.id,
                x=node.x,
                y=node.y,
                **_graphml_attrs(node.attrs),
            )

        signalized_nodes = {
            intersection.node_id
            for intersection in self.intersections
            if intersection.signalizable
        }
        for edge in self.edges:
            graph.add_edge(
                edge.u,
                edge.v,
                key=edge.key,
                edge_id=edge.id,
                length_m=edge.length_m,
                free_flow_speed_mps=edge.free_flow_speed_mps,
                travel_time_s=edge.travel_time_s,
                lanes=edge.lanes,
                capacity=edge.capacity,
                is_signalized=edge.is_signalized or edge.v in signalized_nodes,
                **_graphml_attrs(edge.attrs),
            )

        return graph
