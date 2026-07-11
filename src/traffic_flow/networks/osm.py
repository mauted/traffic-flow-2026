from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import re
from typing import Any, Literal

import networkx as nx

from traffic_flow.networks.base import RoadNetwork


ScaleMode = Literal["auto", "full", "downtown", "sample"]


class NetworkTooLargeError(RuntimeError):
    """Raised when the requested city extract exceeds configured limits."""


def _require_osmnx():
    try:
        import osmnx as ox
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "load_city() requires the optional OSM stack. Run `uv sync` to install osmnx."
        ) from exc
    return ox


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "network"


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_lanes(value: Any) -> int:
    if value is None:
        return 1
    if isinstance(value, list):
        return max(_parse_lanes(item) for item in value)
    match = re.search(r"\d+", str(value))
    return max(int(match.group(0)), 1) if match else 1


def _parse_speed_mps(value: Any) -> float:
    if value is None:
        return 13.4
    if isinstance(value, list):
        return max(_parse_speed_mps(item) for item in value)
    text = str(value).lower()
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return 13.4
    speed = float(match.group(0))
    if "mph" in text:
        speed *= 0.44704
    else:
        speed *= 1000.0 / 3600.0
    return max(speed, 2.5)


def _coerce_attr(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return "|".join(str(item) for item in value)
    return str(value)


def _storage_capacity(length_m: float, lanes: int) -> int:
    storage_per_lane = max(int(length_m // 7.5), 1)
    return max(storage_per_lane * max(lanes, 1), 1)


def _estimate_bbox_area_km2(bounds: tuple[float, float, float, float]) -> float:
    west, south, east, north = bounds
    avg_lat = math.radians((north + south) / 2.0)
    width_m = abs(east - west) * 111_320.0 * math.cos(avg_lat)
    height_m = abs(north - south) * 111_320.0
    return max(width_m * height_m / 1_000_000.0, 0.0)


def _cache_root(cache_dir: str | Path | None) -> Path:
    if cache_dir is None:
        return Path.cwd() / ".cache" / "networks"
    return Path(cache_dir)


def _largest_component(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    if graph.number_of_nodes() == 0:
        return graph.copy()
    component_nodes = max(nx.weakly_connected_components(graph), key=len)
    return graph.subgraph(component_nodes).copy()


def _sample_graph(
    graph: nx.MultiDiGraph,
    *,
    max_nodes: int,
    seed: int,
) -> nx.MultiDiGraph:
    if graph.number_of_nodes() <= max_nodes:
        return graph.copy()

    undirected = graph.to_undirected()
    center = min(graph.nodes, key=lambda node_id: str(node_id))
    queue: deque[Any] = deque([center])
    visited: set[Any] = set()

    while queue and len(visited) < max_nodes:
        node = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        neighbors = list(undirected.neighbors(node))
        neighbors.sort(key=lambda item: str(item))
        for neighbor in neighbors:
            if neighbor not in visited and len(visited) + len(queue) < max_nodes * 2:
                queue.append(neighbor)

    if len(visited) < max_nodes:
        remaining = [node for node in sorted(graph.nodes, key=str) if node not in visited]
        for node in remaining:
            visited.add(node)
            if len(visited) >= max_nodes:
                break

    sampled = graph.subgraph(visited).copy()
    sampled.graph["sample_seed"] = seed
    return _largest_component(sampled)


def _normalized_graph_from_osm(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    normalized = nx.MultiDiGraph()
    normalized.graph["crs"] = str(graph.graph.get("crs", "EPSG:4326"))

    for node_id, data in graph.nodes(data=True):
        normalized.add_node(
            str(node_id),
            x=_safe_float(data.get("x")),
            y=_safe_float(data.get("y")),
            street_count=int(_safe_float(data.get("street_count"), 0.0)),
        )

    for u, v, _, data in graph.edges(keys=True, data=True):
        lanes = _parse_lanes(data.get("lanes"))
        length_m = max(_safe_float(data.get("length"), 1.0), 1.0)
        speed_mps = _parse_speed_mps(data.get("maxspeed"))
        normalized.add_edge(
            str(u),
            str(v),
            edge_id=f"{u}->{v}#{normalized.number_of_edges()}",
            length_m=length_m,
            free_flow_speed_mps=speed_mps,
            travel_time_s=max(length_m / speed_mps, 1.0),
            lanes=lanes,
            capacity=_storage_capacity(length_m, lanes),
            highway=_coerce_attr(data.get("highway")),
            name=_coerce_attr(data.get("name")),
            oneway=bool(data.get("oneway", False)),
            source="osm",
        )

    return normalized


def _write_cache(network: RoadNetwork, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(network.to_graph(), cache_path)


def load_graphml(path: str | Path) -> RoadNetwork:
    graph = nx.read_graphml(Path(path))
    if not isinstance(graph, nx.MultiDiGraph):
        graph = nx.MultiDiGraph(graph)
    return RoadNetwork.from_graph(
        graph,
        meta={
            "cache_path": str(path),
        },
    )


def load_bbox(
    bbox: tuple[float, float, float, float],
    *,
    network_type: str = "drive",
    simplify: bool = True,
    cache: bool = True,
    cache_dir: str | Path | None = None,
) -> RoadNetwork:
    west, south, east, north = bbox
    ox = _require_osmnx()
    graph = ox.graph_from_bbox(
        north=north,
        south=south,
        east=east,
        west=west,
        network_type=network_type,
        simplify=simplify,
    )
    graph = _largest_component(graph)
    network = RoadNetwork.from_graph(
        _normalized_graph_from_osm(graph),
        meta={
            "query": f"bbox:{west},{south},{east},{north}",
            "source": "bbox",
            "network_type": network_type,
            "bbox": bbox,
            "cached": False,
        },
    )

    if cache:
        slug = _slugify(f"bbox-{west}-{south}-{east}-{north}")
        cache_path = _cache_root(cache_dir) / slug / "network.graphml"
        _write_cache(network, cache_path)
        network = RoadNetwork.from_graph(
            network.to_graph(),
            meta={**network.meta, "cached": False, "cache_path": str(cache_path)},
        )

    return network


def load_city(
    city_name: str,
    *,
    network_type: str = "drive",
    simplify: bool = True,
    mode: ScaleMode = "auto",
    max_nodes: int = 2_000,
    cache: bool = True,
    cache_dir: str | Path | None = None,
    downtown_radius_m: int = 2_000,
    sample_seed: int = 24,
    auto_area_threshold_km2: float = 250.0,
) -> RoadNetwork:
    cache_path = (
        _cache_root(cache_dir)
        / _slugify(
            f"{city_name}-{network_type}-{simplify}-{mode}-{max_nodes}-{downtown_radius_m}"
        )
        / "network.graphml"
    )
    if cache and cache_path.exists():
        try:
            cached = load_graphml(cache_path)
        except Exception:
            cache_path.unlink(missing_ok=True)
        else:
            return RoadNetwork.from_graph(
                cached.to_graph(),
                meta={**cached.meta, "cached": True, "cache_path": str(cache_path)},
            )

    ox = _require_osmnx()
    place = ox.geocode_to_gdf(city_name)
    if place.empty:
        raise ValueError(f"Could not resolve city name: {city_name!r}")

    place_geometry = place.geometry.iloc[0]
    centroid = (float(place_geometry.centroid.y), float(place_geometry.centroid.x))
    bounds = tuple(float(value) for value in place_geometry.bounds)
    approx_area_km2 = _estimate_bbox_area_km2(bounds)

    notes: list[str] = []
    mode_used: str = mode

    if mode == "downtown":
        graph = ox.graph_from_point(
            centroid,
            dist=downtown_radius_m,
            network_type=network_type,
            simplify=simplify,
        )
        mode_used = "downtown"
    elif mode == "sample":
        full_graph = ox.graph_from_place(
            city_name,
            network_type=network_type,
            simplify=simplify,
        )
        graph = _sample_graph(_largest_component(full_graph), max_nodes=max_nodes, seed=sample_seed)
        mode_used = "sample"
    elif mode == "full":
        graph = ox.graph_from_place(
            city_name,
            network_type=network_type,
            simplify=simplify,
        )
        graph = _largest_component(graph)
        if graph.number_of_nodes() > max_nodes:
            raise NetworkTooLargeError(
                f"{city_name!r} resolved to {graph.number_of_nodes()} nodes, which exceeds "
                f"max_nodes={max_nodes}. Retry with mode='auto' or a larger limit."
            )
        mode_used = "full"
    else:
        if approx_area_km2 > auto_area_threshold_km2:
            graph = ox.graph_from_point(
                centroid,
                dist=downtown_radius_m,
                network_type=network_type,
                simplify=simplify,
            )
            notes.append(
                "Used a downtown extract because the resolved place bbox is large."
            )
            mode_used = "downtown"
        else:
            graph = ox.graph_from_place(
                city_name,
                network_type=network_type,
                simplify=simplify,
            )
            graph = _largest_component(graph)
            if graph.number_of_nodes() > max_nodes:
                graph = ox.graph_from_point(
                    centroid,
                    dist=downtown_radius_m,
                    network_type=network_type,
                    simplify=simplify,
                )
                notes.append(
                    "Full city extract exceeded max_nodes; switched to a downtown extract."
                )
                mode_used = "downtown"
            else:
                mode_used = "full"

    graph = _largest_component(graph)
    if graph.number_of_nodes() > max_nodes:
        if mode == "full":
            raise NetworkTooLargeError(
                f"{city_name!r} still exceeds max_nodes={max_nodes}. "
                "Use mode='auto', mode='sample', or raise the limit."
            )
        graph = _sample_graph(graph, max_nodes=max_nodes, seed=sample_seed)
        notes.append("Applied deterministic node sampling to stay within max_nodes.")
        if mode_used != "sample":
            mode_used = f"{mode_used}+sample"

    normalized = _normalized_graph_from_osm(graph)
    network = RoadNetwork.from_graph(
        normalized,
        meta={
            "query": city_name,
            "source": "osm",
            "network_type": network_type,
            "mode_requested": mode,
            "mode_used": mode_used,
            "bbox": bounds,
            "approx_area_km2": round(approx_area_km2, 3),
            "cached": False,
            "cache_path": str(cache_path) if cache else None,
            "notes": notes,
            "crs": normalized.graph.get("crs", "EPSG:4326"),
        },
    )

    if cache:
        _write_cache(network, cache_path)
        network = RoadNetwork.from_graph(
            network.to_graph(),
            meta={**network.meta, "cached": False, "cache_path": str(cache_path)},
        )

    return network
