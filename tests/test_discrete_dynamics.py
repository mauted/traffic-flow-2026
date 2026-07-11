from __future__ import annotations

import networkx as nx

from traffic_flow.api import build_simulator
from traffic_flow.networks.base import RoadNetwork


def make_merge_network(*, outbound_capacity: int, outbound_travel_time: float) -> RoadNetwork:
    graph = nx.MultiDiGraph()
    graph.add_node("A", x=0.0, y=0.0)
    graph.add_node("B", x=1.0, y=0.0)
    graph.add_node("C", x=0.0, y=1.0)
    graph.add_node("D", x=2.0, y=0.0)

    graph.add_edge(
        "A",
        "B",
        edge_id="a_b",
        length_m=10.0,
        free_flow_speed_mps=10.0,
        travel_time_s=1.0,
        lanes=1,
        capacity=1,
    )
    graph.add_edge(
        "C",
        "B",
        edge_id="c_b",
        length_m=10.0,
        free_flow_speed_mps=10.0,
        travel_time_s=1.0,
        lanes=1,
        capacity=1,
    )
    graph.add_edge(
        "B",
        "D",
        edge_id="b_d",
        length_m=10.0,
        free_flow_speed_mps=10.0,
        travel_time_s=outbound_travel_time,
        lanes=1,
        capacity=outbound_capacity,
    )

    return RoadNetwork.from_graph(graph, meta={"source": "test"})


def test_signal_phase_controls_queue_release() -> None:
    network = make_merge_network(outbound_capacity=2, outbound_travel_time=1.0)
    simulator = build_simulator(
        network,
        seed=1,
        max_steps=10,
        step_seconds=1,
        signal_cycle_steps=100,
        vehicle_routes=[["a_b", "b_d"], ["c_b", "b_d"]],
    )

    first_step_congestion = simulator.step({"B": 0})
    assert first_step_congestion == 2
    assert simulator.observe()["queues"]["B"] == 2

    second_step_congestion = simulator.step({"B": 0})
    assert second_step_congestion == 1
    assert simulator.observe()["signal_phases"]["B"] == 0

    third_step_congestion = simulator.step({"B": 1})
    assert third_step_congestion == 0
    assert simulator.observe()["signal_phases"]["B"] == 1
    assert simulator.metrics()["vehicles_completed"] >= 1


def test_downstream_capacity_blocks_release() -> None:
    network = make_merge_network(outbound_capacity=1, outbound_travel_time=3.0)
    simulator = build_simulator(
        network,
        seed=1,
        max_steps=10,
        step_seconds=1,
        signal_cycle_steps=100,
        vehicle_routes=[["a_b", "b_d"], ["c_b", "b_d"]],
    )

    simulator.step({"B": 0})
    simulator.step({"B": 0})
    congestion = simulator.step({"B": 1})
    metrics = simulator.metrics()

    assert congestion == 1
    assert metrics["blocked_by_capacity"] >= 1
    assert metrics["queued_vehicles"] == 1
