"""
Vehicular Fog Computing Simulation — main entry point.

Two-layer architecture (professor's spec):

  FOG LAYER   — Internet Topology Zoo (Cogentco backbone).
                Each Zoo node is a fog *core* with a modeled service radius.
                Inter-fog links come from the Zoo graph.
                If Zoo disks leave road gaps, supplementary micro-fog access
                nodes are placed on those roads and attached to the nearest
                Zoo core via the backbone.

  VEHICLE LAYER — OpenStreetMap motorway network (OSMnx).
                Vehicles follow shortest-path routes between intersections.
                At each position a vehicle connects to the closest fog node
                (Zoo core or micro-fog).  A handover occurs whenever a
                nearer node is found (distance-based).

Usage:
    python main.py
"""

import numpy as np

from sim.config import (
    NUM_VEHICLES, VEHICLE_SPEED, SIM_STEPS, RANDOM_SEED,
    ZOO_FOG_RADIUS_KM, MICRO_FOG_RADIUS_KM, ROAD_SAMPLE_SPACING,
    NUM_CLUSTERS,
)
from sim.city_map import (
    load_city_graph, load_road_graph, get_graph_extents,
    get_road_sample_points,
)
from sim.nodes import (
    place_nodes_from_graph,
    check_road_coverage,
    place_micro_fog_nodes,
    nearest_node,
)
from sim.vehicles import create_vehicles
from sim.tracker import CoverageTracker
from sim.visualize import plot_final_state, run_animated
from sim.topology import assign_resources, cluster_nodes
from sim.fog_node import create_fog_nodes
from sim.requests import generate_requests


def main():
    print("=" * 60)
    print("  VEHICULAR FOG COMPUTING SIMULATION")
    print("  Fog layer  : Cogentco Zoo backbone (core fog nodes)")
    print(f"  Zoo radius : {ZOO_FOG_RADIUS_KM} km per core node")
    print(f"  µ-fog rad  : {MICRO_FOG_RADIUS_KM} km per access node")
    print("  Road layer : OpenStreetMap motorways (OSMnx)")
    print(f"  Vehicles   : {NUM_VEHICLES}  |  Speed: {VEHICLE_SPEED} m/s  |  Steps: {SIM_STEPS}")
    print("=" * 60)

    # ── 1. Fog layer: load Cogentco Zoo backbone ──────
    print("\n[1/6] Loading Cogentco Zoo backbone …")
    fog_graph = load_city_graph()          # Cogentco US subgraph (~78 nodes)
    rng_res   = np.random.default_rng(RANDOM_SEED)
    assign_resources(fog_graph, rng_res)   # CPU / bandwidth per node & link

    n_zoo         = fog_graph.number_of_nodes()
    zoo_positions = place_nodes_from_graph(fog_graph)   # shape (N_zoo, 2)

    # Convert km → simulation metres using the projection scale stored in graph.
    proj_scale    = fog_graph.graph['proj_scale']
    zoo_radius_m  = ZOO_FOG_RADIUS_KM  * 1_000 * proj_scale
    micro_radius_m = MICRO_FOG_RADIUS_KM * 1_000 * proj_scale

    print(f"  Zoo core nodes    : {n_zoo}")
    print(f"  Zoo service radius: {ZOO_FOG_RADIUS_KM} km  "
          f"({zoo_radius_m / 1_000:.1f} km in sim-space)")

    # ── 2. Road layer: load OSM motorway network ──────
    print("\n[2/6] Loading road network …")
    road_graph = load_road_graph(fog_graph)    # projected into same sim coords
    x_min, x_max, y_min, y_max = get_graph_extents(road_graph)
    area_w = x_max - x_min
    area_h = y_max - y_min
    print(f"  Road extent: {area_w / 1_000:.0f} km × {area_h / 1_000:.0f} km")

    # ── 3. Coverage test: do Zoo disks cover all roads? ─
    print("\n[3/6] Testing road coverage with Zoo disks …")
    road_samples = get_road_sample_points(road_graph, spacing=ROAD_SAMPLE_SPACING)
    print(f"  Road sample points : {len(road_samples)}")

    zoo_coverage, uncovered_pts = check_road_coverage(
        road_samples, zoo_positions, zoo_radius_m)
    print(f"  Zoo coverage       : {zoo_coverage * 100:.1f}%  "
          f"({len(uncovered_pts)} points uncovered)")

    # ── 4. Micro-fog: fill coverage gaps ─────────────
    micro_positions  = np.empty((0, 2), dtype=float)
    micro_zoo_links  = []   # micro_zoo_links[i] = Zoo core index for micro-fog i

    if len(uncovered_pts) > 0:
        print("\n[4/6] Placing micro-fog access nodes on uncovered roads …")
        micro_positions, micro_zoo_links = place_micro_fog_nodes(
            uncovered_pts, zoo_positions, micro_radius_m)
        n_micro = len(micro_positions)
        print(f"  Micro-fog nodes placed : {n_micro}")

        # Verify coverage after adding micro-fog.
        all_positions = np.vstack([zoo_positions, micro_positions])
        all_radii     = np.concatenate([
            np.full(n_zoo,   zoo_radius_m),
            np.full(n_micro, micro_radius_m),
        ])
        full_cov, still_uncov = check_road_coverage(road_samples, all_positions, all_radii)
        print(f"  Coverage after µ-fog   : {full_cov * 100:.1f}%  "
              f"({len(still_uncov)} points still uncovered)")
    else:
        print("\n[4/6] Zoo disks fully cover all roads — no micro-fog needed.")
        all_positions = zoo_positions
        all_radii     = np.full(n_zoo, zoo_radius_m)
        n_micro       = 0

    # ── 5. Build fog node schedulers (Zoo cores only) ─
    print("\n[5/6] Initialising fog node schedulers …")
    fog_node_objects = create_fog_nodes(fog_graph)   # one FogNode per Zoo core

    # Cluster Zoo nodes for visualisation colouring.
    cluster_labels = None
    if n_zoo <= 2000:
        try:
            cluster_labels, _ = cluster_nodes(fog_graph, NUM_CLUSTERS)
        except Exception:
            pass

    # ── 6. Spawn vehicles on road network ─────────────
    print("\n[6/6] Spawning vehicles …")
    vehicles = create_vehicles(road_graph, NUM_VEHICLES)
    print(f"  {NUM_VEHICLES} vehicles placed on road graph")
    print(f"\n  SUMMARY  Zoo nodes: {n_zoo}  |  Micro-fog: {n_micro}  "
          f"|  Vehicles: {NUM_VEHICLES}")

    # ── Simulation loop ───────────────────────────────
    print(f"\n  Running {SIM_STEPS} steps …")

    tracker  = CoverageTracker(zoo_coverage_before=zoo_coverage,
                               n_micro_fog=n_micro)
    req_rng  = np.random.default_rng(RANDOM_SEED + 1)
    all_reqs = []

    for step in range(SIM_STEPS):

        # Coverage check + handover detection at this timestep.
        tracker.check_step(step, vehicles, all_positions, all_radii)

        for v in vehicles:
            # Find the closest fog node (Zoo core OR micro-fog access node).
            best_idx, _ = nearest_node(v.position, all_positions)

            # Map to a Zoo core for scheduling.
            # If best_idx points to a micro-fog, forward to its Zoo parent.
            if best_idx < n_zoo:
                zoo_idx = best_idx
            else:
                zoo_idx = micro_zoo_links[best_idx - n_zoo]

            # Generate and admit computation requests.
            for req in generate_requests(v, step, req_rng):
                fog_node_objects[zoo_idx].admit_with_fallback(
                    req, step, v.position, fog_node_objects)
                all_reqs.append(req)

        # Advance fog node schedulers.
        for fn in fog_node_objects:
            fn.step(step)

        # Move all vehicles one step along their routes.
        for v in vehicles:
            v.step()

    # Final coverage snapshot.
    tracker.check_step(SIM_STEPS, vehicles, all_positions, all_radii)

    # ── Post-simulation reporting ─────────────────────
    tracker.track_requests(all_reqs, fog_node_objects)
    tracker.print_report()

    tracker.save_logs(
        n_zoo=n_zoo,
        n_micro=n_micro,
        zoo_radius_km=ZOO_FOG_RADIUS_KM,
        micro_radius_km=MICRO_FOG_RADIUS_KM,
        num_vehicles=NUM_VEHICLES,
        area_w=area_w,
        area_h=area_h,
    )

    # ── Visualisation ─────────────────────────────────
    plot_final_state(
        road_graph, all_positions, all_radii, vehicles, tracker,
        cluster_labels=cluster_labels,
        cogentco_graph=fog_graph,
        n_zoo=n_zoo,
        micro_positions=micro_positions,
    )
    run_animated(
        road_graph, all_positions, all_radii, vehicles,
        cluster_labels=cluster_labels,
        cogentco_graph=fog_graph,
        n_zoo=n_zoo,
    )


if __name__ == "__main__":
    main()
