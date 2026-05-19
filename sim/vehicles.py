"""
Vehicle movement along real city roads.
Each vehicle follows a route on the road graph and picks new destinations
when it reaches the end. Vehicles move freely — no clamping.
Each vehicle tracks which fog node it's connected to.
"""

import numpy as np
from sim.config import NUM_VEHICLES, VEHICLE_SPEED, RANDOM_SEED
from sim.city_map import get_random_node, get_random_route, get_node_positions


class Vehicle:
    """A single vehicle that navigates along city roads."""

    def __init__(self, vid, graph, graph_positions, rng):
        self.vid = vid
        self.graph = graph
        self.graph_positions = graph_positions  # {osmid: (x,y)}
        self.rng = rng

        # Start at a random intersection
        start = get_random_node(graph, rng)
        self.current_road_node = start
        self.x, self.y = graph_positions[start]

        # Get initial route
        self.route = []
        self.route_idx = 0
        self._pick_new_route()

        # Interpolation state
        self._edge_progress = 0.0

        # Fog node connection (set by tracker on first check)
        self.connected_fog_node = None

    def _pick_new_route(self):
        """Choose a new random destination and compute route."""
        self.route = get_random_route(self.graph, self.current_road_node, self.rng)
        self.route_idx = 0
        self._edge_progress = 0.0

    def step(self):
        """
        Advance the vehicle by VEHICLE_SPEED meters along its route.
        No clamping — vehicle moves freely on roads.
        Returns (x, y) — the new GPS position.
        """
        remaining = VEHICLE_SPEED

        while remaining > 0:
            if self.route_idx >= len(self.route) - 1:
                self.current_road_node = self.route[-1] if self.route else self.current_road_node
                self._pick_new_route()
                if len(self.route) < 2:
                    break

            n1 = self.route[self.route_idx]
            n2 = self.route[self.route_idx + 1]
            p1 = np.array(self.graph_positions[n1])
            p2 = np.array(self.graph_positions[n2])

            edge_vec = p2 - p1
            edge_len = np.linalg.norm(edge_vec)
            if edge_len < 1e-6:
                self.route_idx += 1
                continue

            already_traveled = self._edge_progress * edge_len
            can_travel = edge_len - already_traveled

            if remaining >= can_travel:
                remaining -= can_travel
                self.route_idx += 1
                self._edge_progress = 0.0
                self.x, self.y = p2[0], p2[1]
                self.current_road_node = n2
            else:
                self._edge_progress += remaining / edge_len
                pos = p1 + edge_vec * self._edge_progress
                self.x, self.y = pos[0], pos[1]
                remaining = 0

        return self.x, self.y

    @property
    def position(self):
        return np.array([self.x, self.y])


def create_vehicles(graph, num=NUM_VEHICLES):
    """Create a fleet of vehicles on the road graph."""
    rng = np.random.default_rng(RANDOM_SEED)
    positions = get_node_positions(graph)
    return [Vehicle(i, graph, positions, rng) for i in range(num)]
