from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Any

import networkx as nx

from traffic_flow.networks.base import RoadEdge, RoadNetwork


@dataclass
class VehicleState:
    vehicle_id: int
    edge_ids: tuple[str, ...]
    edge_index: int
    time_remaining: int
    status: str = "moving"
    wait_steps: int = 0
    completed: bool = False

    @property
    def current_edge_id(self) -> str:
        return self.edge_ids[self.edge_index]

    @property
    def next_edge_id(self) -> str | None:
        next_index = self.edge_index + 1
        if next_index >= len(self.edge_ids):
            return None
        return self.edge_ids[next_index]

    @property
    def is_last_edge(self) -> bool:
        return self.edge_index == len(self.edge_ids) - 1


class DiscreteSimulator:
    def __init__(
        self,
        network: RoadNetwork,
        *,
        num_vehicles: int = 100,
        seed: int | None = None,
        max_steps: int = 500,
        step_seconds: int = 5,
        signal_cycle_steps: int = 6,
        vehicle_routes: list[list[str]] | None = None,
        intersection_service_rate: int | None = None,
    ) -> None:
        self.network = network
        self.num_vehicles = len(vehicle_routes) if vehicle_routes else num_vehicles
        self.seed = 24 if seed is None else seed
        self.max_steps = max_steps
        self.step_seconds = step_seconds
        self.signal_cycle_steps = signal_cycle_steps
        self.vehicle_routes = (
            tuple(tuple(route) for route in vehicle_routes) if vehicle_routes else None
        )
        self.intersection_service_rate = intersection_service_rate

        self.graph = network.to_graph()
        self.edge_lookup: dict[str, RoadEdge] = {edge.id: edge for edge in network.edges}
        self.edge_storage_capacity = {
            edge.id: max(edge.capacity, 1)
            for edge in network.edges
        }
        self.edge_travel_steps = {
            edge.id: max(int(math.ceil(edge.travel_time_s / self.step_seconds)), 1)
            for edge in network.edges
        }
        self.signal_nodes = [
            intersection
            for intersection in network.intersections
            if intersection.signalizable and intersection.incoming_edge_ids
        ]
        self.signal_node_map = {
            intersection.node_id: intersection for intersection in self.signal_nodes
        }
        self.signal_phase_sizes = {
            intersection.node_id: len(intersection.incoming_edge_ids)
            for intersection in self.signal_nodes
        }
        self.incoming_edges_by_node = {
            intersection.node_id: tuple(intersection.incoming_edge_ids)
            for intersection in network.intersections
        }
        self.outgoing_edges_by_node = {
            intersection.node_id: tuple(intersection.outgoing_edge_ids)
            for intersection in network.intersections
        }
        self.edge_service_rate = {
            edge.id: max(
                self.intersection_service_rate
                if self.intersection_service_rate is not None
                else edge.lanes,
                1,
            )
            for edge in network.edges
        }

        self._rng = random.Random(self.seed)
        self._vehicle_counter = 0
        self.reset()

    def reset(self) -> dict[str, Any]:
        self.time = 0
        self.vehicles_completed = 0
        self.last_congestion = 0
        self.last_blocked_by_signal = 0
        self.last_blocked_by_capacity = 0
        self.last_moved_vehicles = 0
        self.edge_occupancy = {edge.id: 0 for edge in self.network.edges}
        self.waiting_queues: dict[str, deque[int]] = {
            edge.id: deque() for edge in self.network.edges
        }
        self.signal_state = {node.node_id: 0 for node in self.signal_nodes}
        self.vehicles_by_id: dict[int, VehicleState] = {}
        self.vehicles = self._spawn_vehicles()
        return self.observe()

    def _spawn_vehicles(self) -> list[VehicleState]:
        vehicle_states: list[VehicleState] = []
        if self.vehicle_routes is not None:
            route_sequences = list(self.vehicle_routes)
        else:
            route_sequences = self._generate_route_sequences()

        for edge_ids in route_sequences:
            if not edge_ids:
                continue

            first_edge_id = edge_ids[0]
            if self.edge_occupancy[first_edge_id] >= self.edge_storage_capacity[first_edge_id]:
                continue

            vehicle = VehicleState(
                vehicle_id=self._vehicle_counter,
                edge_ids=tuple(edge_ids),
                edge_index=0,
                time_remaining=self.edge_travel_steps[first_edge_id],
            )
            self._vehicle_counter += 1
            self.vehicles_by_id[vehicle.vehicle_id] = vehicle
            self.edge_occupancy[first_edge_id] += 1
            vehicle_states.append(vehicle)

        return vehicle_states

    def _generate_route_sequences(self) -> list[tuple[str, ...]]:
        route_sequences: list[tuple[str, ...]] = []
        origins = [node for node in self.graph.nodes if self.graph.out_degree(node) > 0]
        destinations = [node for node in self.graph.nodes if self.graph.in_degree(node) > 0]

        if len(origins) < 2 or len(destinations) < 2:
            return route_sequences

        attempts = 0
        while len(route_sequences) < self.num_vehicles and attempts < self.num_vehicles * 20:
            attempts += 1
            origin = self._rng.choice(origins)
            destination = self._rng.choice(destinations)
            if origin == destination:
                continue
            try:
                node_path = nx.shortest_path(
                    self.graph,
                    source=origin,
                    target=destination,
                    weight="travel_time_s",
                )
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue

            edge_ids = self._node_path_to_edge_ids(node_path)
            if not edge_ids:
                continue

            route_sequences.append(tuple(edge_ids))

        return route_sequences

    def _node_path_to_edge_ids(self, node_path: list[str]) -> list[str]:
        edge_ids: list[str] = []
        for u, v in zip(node_path, node_path[1:]):
            edge_options = self.graph.get_edge_data(u, v)
            if not edge_options:
                return []
            best_data = min(
                edge_options.values(),
                key=lambda data: float(data.get("travel_time_s", 1.0)),
            )
            edge_ids.append(str(best_data["edge_id"]))
        return edge_ids

    def _advance_default_signals(self) -> None:
        if not self.signal_nodes:
            return
        if self.time == 0 or self.time % self.signal_cycle_steps != 0:
            return
        for intersection in self.signal_nodes:
            self.signal_state[intersection.node_id] = (
                self.signal_state[intersection.node_id] + 1
            ) % self.signal_phase_sizes[intersection.node_id]

    def _apply_actions(self, actions: dict[str, int] | None) -> None:
        if not actions:
            return
        for node_id, action in actions.items():
            if node_id not in self.signal_phase_sizes:
                continue
            self.signal_state[node_id] = int(action) % self.signal_phase_sizes[node_id]

    def _next_vehicle_in_queue(self, edge_id: str) -> VehicleState | None:
        queue = self.waiting_queues[edge_id]
        while queue:
            vehicle = self.vehicles_by_id.get(queue[0])
            if vehicle is not None and vehicle.status == "queued" and not vehicle.completed:
                return vehicle
            queue.popleft()
        return None

    def _service_queues(self) -> tuple[int, int, int]:
        moved_vehicles = 0
        blocked_by_capacity = 0
        blocked_by_signal = 0

        for node_id in sorted(self.incoming_edges_by_node):
            incoming_edges = list(self.incoming_edges_by_node[node_id])
            if not incoming_edges:
                continue

            if node_id in self.signal_node_map:
                active_index = self.signal_state[node_id] % len(incoming_edges)
                allowed_edges = {incoming_edges[active_index]}
                blocked_by_signal += sum(
                    len(self.waiting_queues[edge_id])
                    for index, edge_id in enumerate(incoming_edges)
                    if index != active_index
                )
            else:
                allowed_edges = set(incoming_edges)

            for edge_id in incoming_edges:
                if edge_id not in allowed_edges:
                    continue

                quota = self.edge_service_rate[edge_id]
                for _ in range(quota):
                    vehicle = self._next_vehicle_in_queue(edge_id)
                    if vehicle is None:
                        break

                    next_edge_id = vehicle.next_edge_id
                    if next_edge_id is None:
                        self.waiting_queues[edge_id].popleft()
                        self.edge_occupancy[edge_id] = max(self.edge_occupancy[edge_id] - 1, 0)
                        vehicle.completed = True
                        vehicle.status = "completed"
                        self.vehicles_completed += 1
                        moved_vehicles += 1
                        continue

                    if self.edge_occupancy[next_edge_id] >= self.edge_storage_capacity[next_edge_id]:
                        blocked_by_capacity += 1
                        break

                    self.waiting_queues[edge_id].popleft()
                    self.edge_occupancy[edge_id] = max(self.edge_occupancy[edge_id] - 1, 0)
                    self.edge_occupancy[next_edge_id] += 1
                    vehicle.edge_index += 1
                    vehicle.time_remaining = self.edge_travel_steps[next_edge_id]
                    vehicle.status = "moving"
                    moved_vehicles += 1

        return moved_vehicles, blocked_by_capacity, blocked_by_signal

    def _advance_moving_vehicles(self, moving_vehicle_ids: list[int]) -> None:
        for vehicle_id in moving_vehicle_ids:
            vehicle = self.vehicles_by_id.get(vehicle_id)
            if vehicle is None or vehicle.completed or vehicle.status != "moving":
                continue

            if vehicle.time_remaining > 0:
                vehicle.time_remaining -= 1

            if vehicle.time_remaining > 0:
                continue

            current_edge_id = vehicle.current_edge_id
            if vehicle.is_last_edge:
                self.edge_occupancy[current_edge_id] = max(
                    self.edge_occupancy[current_edge_id] - 1,
                    0,
                )
                vehicle.completed = True
                vehicle.status = "completed"
                self.vehicles_completed += 1
                continue

            vehicle.status = "queued"
            vehicle.time_remaining = 0
            self.waiting_queues[current_edge_id].append(vehicle.vehicle_id)

    def _queued_vehicle_count(self) -> int:
        return sum(len(queue) for queue in self.waiting_queues.values())

    def _moving_vehicle_count(self) -> int:
        return sum(1 for vehicle in self.vehicles if vehicle.status == "moving")

    def _queue_lengths_by_node(self) -> dict[str, int]:
        queue_lengths: dict[str, int] = {}
        for node_id, incoming_edges in self.incoming_edges_by_node.items():
            queue_lengths[node_id] = sum(
                len(self.waiting_queues[edge_id]) for edge_id in incoming_edges
            )
        return queue_lengths

    def _density_by_node(self) -> dict[str, float]:
        densities: dict[str, float] = {}
        for node_id in self.incoming_edges_by_node:
            incident_edges = (
                set(self.incoming_edges_by_node.get(node_id, ()))
                | set(self.outgoing_edges_by_node.get(node_id, ()))
            )
            if not incident_edges:
                densities[node_id] = 0.0
                continue

            occupancy = sum(self.edge_occupancy[edge_id] for edge_id in incident_edges)
            capacity = sum(self.edge_storage_capacity[edge_id] for edge_id in incident_edges)
            densities[node_id] = occupancy / max(capacity, 1)
        return densities

    def step(self, actions: dict[str, int] | None = None) -> int:
        if self.done():
            return self.last_congestion

        self.time += 1
        moving_vehicle_ids = [
            vehicle.vehicle_id for vehicle in self.vehicles if vehicle.status == "moving"
        ]
        queued_vehicle_ids = [
            vehicle.vehicle_id for vehicle in self.vehicles if vehicle.status == "queued"
        ]

        self._advance_default_signals()
        self._apply_actions(actions)

        moved_vehicles, blocked_by_capacity, blocked_by_signal = self._service_queues()
        for vehicle_id in queued_vehicle_ids:
            vehicle = self.vehicles_by_id.get(vehicle_id)
            if vehicle is not None and vehicle.status == "queued":
                vehicle.wait_steps += 1

        self._advance_moving_vehicles(moving_vehicle_ids)

        self.vehicles = [
            vehicle for vehicle in self.vehicles if not vehicle.completed
        ]
        self.last_moved_vehicles = moved_vehicles
        self.last_blocked_by_capacity = blocked_by_capacity
        self.last_blocked_by_signal = blocked_by_signal
        self.last_congestion = self._queued_vehicle_count()
        return self.last_congestion

    def observe(self) -> dict[str, Any]:
        return {
            "time": self.time,
            "vehicles_active": len(self.vehicles),
            "vehicles_completed": self.vehicles_completed,
            "vehicles_moving": self._moving_vehicle_count(),
            "queued_vehicles": self._queued_vehicle_count(),
            "queues": self._queue_lengths_by_node(),
            "densities": self._density_by_node(),
            "signal_phases": dict(self.signal_state),
        }

    def metrics(self) -> dict[str, Any]:
        total_wait_steps = sum(
            vehicle.wait_steps for vehicle in self.vehicles_by_id.values()
        )
        total_vehicles = max(len(self.vehicles_by_id), 1)
        return {
            "time": self.time,
            "vehicles_active": len(self.vehicles),
            "vehicles_completed": self.vehicles_completed,
            "vehicles_moving": self._moving_vehicle_count(),
            "queued_vehicles": self._queued_vehicle_count(),
            "last_congestion": self.last_congestion,
            "blocked_by_signal": self.last_blocked_by_signal,
            "blocked_by_capacity": self.last_blocked_by_capacity,
            "moved_vehicles": self.last_moved_vehicles,
            "mean_wait_steps": total_wait_steps / total_vehicles,
            "done_reason": self.done_reason(),
            "node_count": self.network.node_count,
            "edge_count": self.network.edge_count,
        }

    def is_drained(self) -> bool:
        return not self.vehicles

    def time_limit_reached(self) -> bool:
        return self.time >= self.max_steps

    def done_reason(self) -> str | None:
        if self.is_drained():
            return "drained"
        if self.time_limit_reached():
            return "time_limit"
        return None

    def done(self) -> bool:
        return self.time_limit_reached() or self.is_drained()
