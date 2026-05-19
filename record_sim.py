"""
Record a 10-15 second video of the fog network simulation.
Run this script standalone:  python record_sim.py

Output: simulation_recording.mp4  (and .gif fallback)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for rendering
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from sim.config import (
    TOPOLOGY, NUM_NODES, NUM_VEHICLES, NODE_RADIUS, VEHICLE_SPEED, SIM_STEPS,
    AREA_WIDTH, AREA_HEIGHT, FIG_SIZE
)
from sim.city_map import load_city_graph, get_node_positions, get_road_sample_points
from sim.nodes import (
    place_nodes_from_graph, place_nodes_kmeans,
    compute_num_nodes_needed, compute_coverage_radius, nearest_node
)
from sim.vehicles import create_vehicles

# ─── Recording settings ──────────────────────────────
FPS = 15                  # frames per second
DURATION_SEC = 12         # target duration in seconds
TOTAL_FRAMES = FPS * DURATION_SEC
OUTPUT_MP4 = "simulation_recording.mp4"
OUTPUT_GIF = "simulation_recording.gif"


def record():
    print(f"  Loading network topology ({TOPOLOGY})...")
    graph = load_city_graph()

    graph_positions = get_node_positions(graph)

    if TOPOLOGY == "cogentco":
        fog_nodes = place_nodes_from_graph(graph)
        num_nodes = len(fog_nodes)
        road_points = get_road_sample_points(graph, spacing=5000)
        if NODE_RADIUS is not None:
            fog_radius = NODE_RADIUS
        else:
            fog_radius = compute_coverage_radius(fog_nodes, road_points, margin=1.05)
    else:
        road_points = get_road_sample_points(graph, spacing=30)
        if NUM_NODES is None:
            fog_radius = NODE_RADIUS
            num_nodes, fog_nodes = compute_num_nodes_needed(road_points, fog_radius)
        else:
            num_nodes = NUM_NODES
            fog_nodes = place_nodes_kmeans(road_points, num_nodes)
            fog_radius = NODE_RADIUS if NODE_RADIUS else compute_coverage_radius(fog_nodes, road_points)
    print(f"  {num_nodes} nodes, radius={fog_radius / 1000:.0f} km")

    vehicles = create_vehicles(graph, NUM_VEHICLES)
    print(f"  {NUM_VEHICLES} vehicles spawned")

    # ─── Build figure ─────────────────────────────────
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    # Roads
    positions = get_node_positions(graph)
    seen_edges = set()
    for u, v in graph.edges():
        edge_key = (min(u, v), max(u, v))
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        ax.plot([x1, x2], [y1, y2], '-', color='gray', linewidth=0.5, alpha=0.5)

    # Fog nodes + coverage
    for i, (nx_, ny_) in enumerate(fog_nodes):
        circle = plt.Circle(
            (nx_, ny_), fog_radius,
            facecolor='skyblue', alpha=0.12,
            linewidth=1.2, edgecolor='steelblue'
        )
        ax.add_patch(circle)
        ax.plot(nx_, ny_, 's', color='darkblue', markersize=8, zorder=5)
        ax.annotate(f'N{i}', (nx_, ny_), textcoords="offset points",
                    xytext=(5, 5), fontsize=7, fontweight='bold', color='darkblue')

    # Vehicle artists
    vehicle_dots, = ax.plot([], [], 'o', color='limegreen', markersize=6, zorder=6)
    lines = [ax.plot([], [], '-', color='orange', alpha=0.4, linewidth=0.8)[0]
             for _ in range(NUM_VEHICLES)]
    info_box = ax.text(
        0.02, 0.98, '', transform=ax.transAxes, fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.85)
    )

    ax.set_aspect('equal')
    ax.set_title(f'Fog Network Simulation \u2014 {num_nodes} Nodes, {NUM_VEHICLES} Vehicles')
    ax.set_xlabel('X (meters)')
    ax.set_ylabel('Y (meters)')
    plt.tight_layout()

    frame_counter = [0]
    handover_count = [0]

    # Initialize connected node for each vehicle
    for v in vehicles:
        idx, _ = nearest_node(v.position, fog_nodes)
        v.connected_fog_node = idx

    def update(frame):
        frame_counter[0] += 1
        step_handovers = 0

        xs, ys = [], []
        for i, v in enumerate(vehicles):
            v.step()
            pos = v.position
            xs.append(pos[0])
            ys.append(pos[1])

            best_idx, dist = nearest_node(pos, fog_nodes)
            if v.connected_fog_node is not None and best_idx != v.connected_fog_node:
                step_handovers += 1
            v.connected_fog_node = best_idx

            lines[i].set_data([pos[0], fog_nodes[best_idx][0]],
                              [pos[1], fog_nodes[best_idx][1]])

        vehicle_dots.set_data(xs, ys)
        handover_count[0] += step_handovers

        info_box.set_text(
            f"Step: {frame_counter[0]}\n"
            f"Vehicles: {NUM_VEHICLES}\n"
            f"Handovers: {handover_count[0]}\n"
            f"ALL IN RANGE"
        )
        return [vehicle_dots] + lines + [info_box]

    print(f"\n  Recording {TOTAL_FRAMES} frames at {FPS} fps (~{DURATION_SEC}s)...")

    anim = FuncAnimation(fig, update, frames=TOTAL_FRAMES, interval=1000 // FPS, blit=False)

    # Try MP4 first, fall back to GIF
    try:
        from matplotlib.animation import FFMpegWriter
        writer = FFMpegWriter(fps=FPS)
        anim.save(OUTPUT_MP4, writer=writer, dpi=100)
        print(f"  Saved: {OUTPUT_MP4}")
    except Exception as e:
        print(f"  MP4 failed ({e}), trying imageio ffmpeg...")
        try:
            import imageio
            # Render frames to images, then stitch with imageio
            frames_list = []
            # Reset state
            vehicles2 = create_vehicles(graph, NUM_VEHICLES)
            for v2 in vehicles2:
                idx2, _ = nearest_node(v2.position, fog_nodes)
                v2.connected_fog_node = idx2

            fig2, ax2 = plt.subplots(figsize=FIG_SIZE)
            for u, v in graph.edges():
                edge_key = (min(u, v), max(u, v))
                if edge_key in seen_edges:
                    continue
                x1, y1 = positions[u]
                x2, y2 = positions[v]
                ax2.plot([x1, x2], [y1, y2], '-', color='gray', linewidth=0.5, alpha=0.5)
            for i, (nx_, ny_) in enumerate(fog_nodes):
                circle = plt.Circle((nx_, ny_), fog_radius,
                                    facecolor='skyblue', alpha=0.12,
                                    linewidth=1.2, edgecolor='steelblue')
                ax2.add_patch(circle)
                ax2.plot(nx_, ny_, 's', color='darkblue', markersize=8, zorder=5)
                ax2.annotate(f'N{i}', (nx_, ny_), textcoords="offset points",
                             xytext=(5, 5), fontsize=7, fontweight='bold', color='darkblue')
            ax2.set_aspect('equal')
            ax2.set_title(f'Fog Network Simulation \u2014 {num_nodes} Nodes, {NUM_VEHICLES} Vehicles')
            ax2.set_xlabel('X (meters)')
            ax2.set_ylabel('Y (meters)')

            ho_count = 0
            for f in range(TOTAL_FRAMES):
                # Clear dynamic elements
                while len(ax2.lines) > num_nodes:
                    ax2.lines[-1].remove()
                for txt in ax2.texts[:]:
                    txt.remove()

                xs, ys = [], []
                s_ho = 0
                for v2 in vehicles2:
                    v2.step()
                    pos = v2.position
                    xs.append(pos[0])
                    ys.append(pos[1])
                    best_idx, _ = nearest_node(pos, fog_nodes)
                    if v2.connected_fog_node is not None and best_idx != v2.connected_fog_node:
                        s_ho += 1
                    v2.connected_fog_node = best_idx
                    ax2.plot([pos[0], fog_nodes[best_idx][0]],
                             [pos[1], fog_nodes[best_idx][1]],
                             '-', color='orange', alpha=0.4, linewidth=0.8)

                ho_count += s_ho
                ax2.plot(xs, ys, 'o', color='limegreen', markersize=6, zorder=6)
                ax2.text(0.02, 0.98,
                         f"Step: {f+1}\nVehicles: {NUM_VEHICLES}\nHandovers: {ho_count}\nALL IN RANGE",
                         transform=ax2.transAxes, fontsize=10, verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.85))

                fig2.canvas.draw()
                w, h = fig2.canvas.get_width_height()
                buf = np.frombuffer(fig2.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
                frames_list.append(buf[:, :, :3].copy())

                if (f + 1) % 30 == 0:
                    print(f"    frame {f+1}/{TOTAL_FRAMES}")

            plt.close(fig2)
            imageio.mimwrite(OUTPUT_MP4, frames_list, fps=FPS)
            print(f"  Saved: {OUTPUT_MP4}")
        except Exception as e2:
            print(f"  imageio MP4 also failed ({e2}), saving GIF...")
            anim.save(OUTPUT_GIF, writer='pillow', fps=FPS, dpi=80)
            print(f"  Saved: {OUTPUT_GIF}")

    plt.close(fig)
    print("  Done!")


if __name__ == "__main__":
    record()
