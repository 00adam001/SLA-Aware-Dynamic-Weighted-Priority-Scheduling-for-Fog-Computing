"""
Visualization — geographic proof plot and live animation.
Draws the network in real lat/lon coordinates on a US map background.
Uses geopandas for state outlines (falls back gracefully if unavailable).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.cm as cm

from sim.config import (
    NUM_VEHICLES,
    ANIMATION_INTERVAL, ANIMATION_FRAMES, FIG_SIZE,
    SAVE_PLOT, PLOT_FILENAME, PLOT_DPI
)
from sim.nodes import nearest_node


# ─── Projection helpers ───────────────────────────────────────────────────────

def _sim_to_geo(xs, ys, cogentco_graph):
    """Convert simulation (x, y) arrays to (lons, lats) for plotting."""
    from sim.topology import invert_projection
    lats, lons = invert_projection(xs, ys, cogentco_graph)
    return lons, lats   # matplotlib uses (x=lon, y=lat)


# ─── Map background ───────────────────────────────────────────────────────────

def _load_land():
    """Return world land GeoDataFrame via geodatasets, or None."""
    try:
        import geopandas as gpd
        import geodatasets
        return gpd.read_file(geodatasets.get_path('naturalearth land'))
    except Exception:
        return None


def _draw_map_background(ax):
    """Draw world land background."""
    gdf = _load_land()
    if gdf is not None:
        gdf.plot(ax=ax, color='#f5f5f0', edgecolor='#aaaaaa',
                 linewidth=0.6, zorder=0)
    else:
        ax.set_facecolor('#f5f5f0')


# ─── Road network ─────────────────────────────────────────────────────────────

def _draw_roads_geo(ax, road_graph, cogentco_graph):
    """Draw road edges in geographic coordinates."""
    seen = set()
    for u, v in road_graph.edges():
        edge_key = (min(u, v), max(u, v))
        if edge_key in seen:
            continue
        seen.add(edge_key)
        x1 = road_graph.nodes[u]['x']
        y1 = road_graph.nodes[u]['y']
        x2 = road_graph.nodes[v]['x']
        y2 = road_graph.nodes[v]['y']
        lons, lats = _sim_to_geo([x1, x2], [y1, y2], cogentco_graph)
        ax.plot(lons, lats, '-', color='#888888', linewidth=0.4,
                alpha=0.6, zorder=1)


# ─── Fog nodes ────────────────────────────────────────────────────────────────

def _draw_fog_nodes_geo(ax, cogentco_graph, cluster_labels=None,
                        zoo_radius_km=None, micro_positions_sim=None):
    """Draw Zoo core fog nodes (and optionally micro-fog nodes) in geographic
    coordinates with their service-radius disks.
    """
    from matplotlib.collections import EllipseCollection

    nodes_sorted = sorted(cogentco_graph.nodes)
    n_nodes      = len(nodes_sorted)

    lons_arr = np.array([float(cogentco_graph.nodes[nid]['Longitude']) for nid in nodes_sorted])
    lats_arr = np.array([float(cogentco_graph.nodes[nid]['Latitude'])  for nid in nodes_sorted])

    # Service radius in degrees latitude (1 deg ≈ 111 km).
    r_km  = zoo_radius_km if zoo_radius_km is not None else 150.0
    r_deg = r_km / 111.0

    if cluster_labels is not None:
        n_clusters  = len(set(cluster_labels))
        cmap        = cm.get_cmap('tab10', n_clusters)
        face_colors = [cmap(cluster_labels[i]) for i in range(n_nodes)]
        edge_colors = face_colors
    else:
        face_colors = '#1a3c8f'
        edge_colors = '#1a3c8f'

    # Zoo core coverage disks.
    ec = EllipseCollection(
        widths=2 * r_deg, heights=2 * r_deg, angles=0,
        units='xy',
        facecolors=face_colors, alpha=0.10,
        edgecolors=edge_colors, linewidths=0.5,
        offsets=np.column_stack([lons_arr, lats_arr]),
        offset_transform=ax.transData,
        zorder=2,
    )
    ax.add_collection(ec)
    ax.scatter(lons_arr, lats_arr, s=60,
               c='#1a3c8f' if cluster_labels is None
               else [cm.get_cmap('tab10', len(set(cluster_labels)))(cluster_labels[i])
                     for i in range(n_nodes)],
               marker='s', zorder=5, linewidths=0, label='Zoo core')

    # Zoo backbone links.
    for u, v in cogentco_graph.edges():
        try:
            lonu = float(cogentco_graph.nodes[u]['Longitude'])
            latu = float(cogentco_graph.nodes[u]['Latitude'])
            lonv = float(cogentco_graph.nodes[v]['Longitude'])
            latv = float(cogentco_graph.nodes[v]['Latitude'])
            ax.plot([lonu, lonv], [latu, latv], '-',
                    color='#1a3c8f', alpha=0.25, linewidth=0.8, zorder=2)
        except Exception:
            pass

    # Micro-fog access nodes (small disks).
    if micro_positions_sim is not None and len(micro_positions_sim) > 0:
        mlons, mlats = _sim_to_geo(
            micro_positions_sim[:, 0], micro_positions_sim[:, 1], cogentco_graph)
        micro_r_deg = 5.0 / 111.0   # 5 km
        mec = EllipseCollection(
            widths=2 * micro_r_deg, heights=2 * micro_r_deg, angles=0,
            units='xy',
            facecolors='darkorange', alpha=0.15,
            edgecolors='darkorange', linewidths=0.4,
            offsets=np.column_stack([mlons, mlats]),
            offset_transform=ax.transData,
            zorder=3,
        )
        ax.add_collection(mec)
        ax.scatter(mlons, mlats, s=18, c='darkorange',
                   marker='^', zorder=6, linewidths=0, label='Micro-fog')


# ─── Static geographic plot ───────────────────────────────────────────────────

def plot_final_state(road_graph, fog_nodes, fog_radii, vehicles, tracker,
                     cluster_labels=None, cogentco_graph=None,
                     n_zoo=0, micro_positions=None):
    """
    Geographic proof plot — Zoo core fog nodes, micro-fog access nodes, and
    vehicles shown in real lat/lon on a US map background.

    Parameters
    ----------
    n_zoo : int
        Number of leading entries in fog_nodes that are Zoo core nodes.
        Entries with index >= n_zoo are micro-fog access nodes.
    micro_positions : ndarray or None
        Simulation-coordinate positions of micro-fog nodes, shape (K, 2).
    cogentco_graph : nx.DiGraph
        Fog backbone graph (Cogentco).  Required for geographic projection.
        Falls back to simulation-coordinate plot if None.
    """
    if cogentco_graph is None:
        _plot_sim_coords(road_graph, fog_nodes, fog_radii, vehicles, tracker,
                         cluster_labels)
        return

    from sim.config import ZOO_FOG_RADIUS_KM

    _, ax = plt.subplots(figsize=FIG_SIZE)
    _draw_map_background(ax)
    _draw_roads_geo(ax, road_graph, cogentco_graph)
    _draw_fog_nodes_geo(ax, cogentco_graph, cluster_labels,
                        zoo_radius_km=ZOO_FOG_RADIUS_KM,
                        micro_positions_sim=micro_positions)

    nodes_sorted = sorted(cogentco_graph.nodes)
    n_zoo_nodes  = n_zoo if n_zoo > 0 else len(nodes_sorted)
    radii_arr    = (np.asarray(fog_radii) if hasattr(fog_radii, '__len__')
                    else np.full(len(fog_nodes), fog_radii))

    # Vehicles — draw connection line to their connected fog node.
    for v in vehicles:
        pos  = v.position
        vlon, vlat = _sim_to_geo([pos[0]], [pos[1]], cogentco_graph)
        vlon, vlat = float(vlon[0]), float(vlat[0])

        conn = v.connected_fog_node
        if conn is None:
            conn, _ = nearest_node(pos, fog_nodes)

        # Determine the geographic position of the connected node.
        if conn < n_zoo_nodes:
            conn_nid = nodes_sorted[conn]
            fog_lon  = float(cogentco_graph.nodes[conn_nid]['Longitude'])
            fog_lat  = float(cogentco_graph.nodes[conn_nid]['Latitude'])
        else:
            # Micro-fog node — convert sim coords to geo.
            micro_x  = fog_nodes[conn, 0]
            micro_y  = fog_nodes[conn, 1]
            flons, flats = _sim_to_geo([micro_x], [micro_y], cogentco_graph)
            fog_lon, fog_lat = float(flons[0]), float(flats[0])

        _, dist = nearest_node(pos, fog_nodes)
        ax.plot([vlon, fog_lon], [vlat, fog_lat], '-',
                color='orange', alpha=0.5, linewidth=0.7, zorder=3)
        color = 'green' if dist <= radii_arr[conn] else 'red'
        ax.plot(vlon, vlat, 'o', color=color, markersize=5, zorder=6)

    from sim.config import REGION_BBOX
    lat_min, lat_max, lon_min, lon_max = REGION_BBOX
    pad = (lat_max - lat_min) * 0.05
    ax.set_xlim(lon_min - pad, lon_max + pad)
    ax.set_ylim(lat_min - pad, lat_max + pad)
    lat_mid = (lat_min + lat_max) / 2
    ax.set_aspect(1.0 / np.cos(np.radians(lat_mid)))

    n_micro = len(micro_positions) if micro_positions is not None else 0
    ax.set_title(
        f'Vehicular Fog Network — {n_zoo_nodes} Zoo Core + {n_micro} Micro-fog Nodes\n'
        f'{NUM_VEHICLES} Vehicles | Violations: {tracker.violations} '
        f'| Handovers: {len(tracker.handovers)}',
        fontsize=12,
    )
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    if n_micro > 0:
        ax.legend(loc='lower right', fontsize=8)

    total_steps = len(tracker.step_log)
    zoo_cov = getattr(tracker, 'zoo_road_coverage', None)
    proof_text = (
        (f"Zoo road cov.: {zoo_cov * 100:.1f}%\n" if zoo_cov is not None else '') +
        f"Micro-fog added: {n_micro}\n"
        f"Steps: {total_steps}\n"
        f"Violations: {tracker.violations}\n"
        f"Handovers: {len(tracker.handovers)}"
    )
    bg = 'lightgreen' if tracker.is_perfect else 'lightyellow'
    ax.text(0.02, 0.98, proof_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor=bg, alpha=0.85))

    plt.tight_layout()
    if SAVE_PLOT:
        plt.savefig(PLOT_FILENAME, dpi=PLOT_DPI, bbox_inches='tight')
        print(f"\n  Plot saved to: {PLOT_FILENAME}")
    plt.show()


# ─── Geographic animation ─────────────────────────────────────────────────────

def run_animated(road_graph, fog_nodes, fog_radii, vehicles,
                 cluster_labels=None, cogentco_graph=None, n_zoo=0):
    """
    Live animation in geographic coordinates.
    Vehicles move on the real US road network shown on a US map.

    Parameters
    ----------
    n_zoo : int
        Number of leading entries in fog_nodes that are Zoo core nodes.
    """
    if cogentco_graph is None:
        return _run_animated_sim_coords(road_graph, fog_nodes, fog_radii,
                                        vehicles, cluster_labels)

    nodes_sorted = sorted(cogentco_graph.nodes)
    n_zoo_nodes  = n_zoo if n_zoo > 0 else len(nodes_sorted)
    n_nodes      = len(fog_nodes)
    radii_arr    = (np.asarray(fog_radii) if hasattr(fog_radii, '__len__')
                    else np.full(n_nodes, fog_radii))


    fig, ax = plt.subplots(figsize=FIG_SIZE)

    _draw_map_background(ax)
    _draw_roads_geo(ax, road_graph, cogentco_graph)
    _draw_fog_nodes_geo(ax, cogentco_graph, cluster_labels)

    vehicle_dots, = ax.plot([], [], 'o', color='limegreen', markersize=4, zorder=6)
    lines = [ax.plot([], [], '-', color='orange', alpha=0.35,
                     linewidth=0.7)[0] for _ in range(len(vehicles))]
    step_text = ax.text(
        0.02, 0.98, '', transform=ax.transAxes, fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.85)
    )

    from sim.config import REGION_BBOX
    lat_min, lat_max, lon_min, lon_max = REGION_BBOX
    pad = (lat_max - lat_min) * 0.05
    ax.set_xlim(lon_min - pad, lon_max + pad)
    ax.set_ylim(lat_min - pad, lat_max + pad)
    lat_mid = (lat_min + lat_max) / 2
    ax.set_aspect(1.0 / np.cos(np.radians(lat_mid)))
    ax.set_title(
        f'Fog Network Simulation (Live) — {n_nodes} Nodes, {NUM_VEHICLES} Vehicles'
    )
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')

    frame_counter = [0]
    handover_count = [0]

    def update(frame):
        frame_counter[0] += 1
        all_covered = True
        step_handovers = 0

        vlons, vlats = [], []
        for i, v in enumerate(vehicles):
            v.step()
            pos = v.position
            vlon, vlat = _sim_to_geo([pos[0]], [pos[1]], cogentco_graph)
            vlon, vlat = float(vlon[0]), float(vlat[0])
            vlons.append(vlon)
            vlats.append(vlat)

            best_idx, dist = nearest_node(pos, fog_nodes)
            if v.connected_fog_node is not None and best_idx != v.connected_fog_node:
                step_handovers += 1
            v.connected_fog_node = best_idx

            # Geo position of the connected fog node (Zoo core or micro-fog).
            if best_idx < n_zoo_nodes:
                conn_nid = nodes_sorted[best_idx]
                fog_lon  = float(cogentco_graph.nodes[conn_nid]['Longitude'])
                fog_lat  = float(cogentco_graph.nodes[conn_nid]['Latitude'])
            else:
                fx = fog_nodes[best_idx, 0]
                fy = fog_nodes[best_idx, 1]
                flons, flats = _sim_to_geo([fx], [fy], cogentco_graph)
                fog_lon, fog_lat = float(flons[0]), float(flats[0])
            lines[i].set_data([vlon, fog_lon], [vlat, fog_lat])

            if dist > radii_arr[best_idx]:
                all_covered = False

        vehicle_dots.set_data(vlons, vlats)
        handover_count[0] += step_handovers

        status = "ALL IN RANGE" if all_covered else "VIOLATION!"
        step_text.set_text(
            f"Step: {frame_counter[0]}\n"
            f"Vehicles: {len(vehicles)}\n"
            f"Handovers: {handover_count[0]}\n"
            f"{status}"
        )
        step_text.get_bbox_patch().set_facecolor(
            'lightgreen' if all_covered else 'salmon')

        return [vehicle_dots] + lines + [step_text]

    anim = FuncAnimation(fig, update, frames=ANIMATION_FRAMES,
                         interval=ANIMATION_INTERVAL, blit=False)
    plt.tight_layout()
    plt.show()
    return anim


# ─── Legacy fallbacks (simulation coordinates) ───────────────────────────────

def _get_node_positions_sim(graph):
    return {n: (graph.nodes[n]['x'], graph.nodes[n]['y']) for n in graph.nodes}


def _plot_sim_coords(graph, fog_nodes, fog_radii, vehicles, tracker,
                     cluster_labels=None):
    """Fallback: plot in simulation metres (no map background)."""
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    positions = _get_node_positions_sim(graph)
    seen = set()
    for u, v in graph.edges():
        ek = (min(u, v), max(u, v))
        if ek in seen:
            continue
        seen.add(ek)
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        ax.plot([x1, x2], [y1, y2], '-', color='gray', linewidth=0.5, alpha=0.5)

    n_nodes = len(fog_nodes)
    radii_arr = (np.asarray(fog_radii) if hasattr(fog_radii, '__len__')
                 else np.full(n_nodes, fog_radii))
    for i, (nx_, ny_) in enumerate(fog_nodes):
        circle = plt.Circle((nx_, ny_), radii_arr[i],
                             facecolor='darkblue', alpha=0.06,
                             linewidth=0.8, edgecolor='darkblue')
        ax.add_patch(circle)
        ax.plot(nx_, ny_, 's', color='darkblue', markersize=5, zorder=5)

    for v in vehicles:
        pos = v.position
        conn = v.connected_fog_node
        if conn is None:
            conn, _ = nearest_node(pos, fog_nodes)
        _, dist = nearest_node(pos, fog_nodes)
        ax.plot([pos[0], fog_nodes[conn][0]], [pos[1], fog_nodes[conn][1]],
                '-', color='orange', alpha=0.5, linewidth=1.0)
        color = 'green' if dist <= radii_arr[conn] else 'red'
        ax.plot(pos[0], pos[1], 'o', color=color, markersize=5, zorder=6)

    ax.set_aspect('equal')
    plt.tight_layout()
    plt.show()


def _run_animated_sim_coords(graph, fog_nodes, fog_radii, vehicles,
                              cluster_labels=None):
    """Fallback animation in simulation coordinates."""
    radii_arr = (np.asarray(fog_radii) if hasattr(fog_radii, '__len__')
                 else np.full(len(fog_nodes), fog_radii))
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    positions = _get_node_positions_sim(graph)
    seen = set()
    for u, v in graph.edges():
        ek = (min(u, v), max(u, v))
        if ek in seen:
            continue
        seen.add(ek)
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        ax.plot([x1, x2], [y1, y2], '-', color='gray', linewidth=0.5, alpha=0.5)

    vehicle_dots, = ax.plot([], [], 'o', color='limegreen', markersize=5, zorder=6)
    lines = [ax.plot([], [], '-', color='orange', alpha=0.4,
                     linewidth=0.8)[0] for _ in range(len(vehicles))]
    step_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, fontsize=10,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='lightgreen',
                                  alpha=0.85))
    ax.set_aspect('equal')

    frame_counter = [0]
    handover_count = [0]

    def update(frame):
        frame_counter[0] += 1
        all_covered = True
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
            if dist > radii_arr[best_idx]:
                all_covered = False
        vehicle_dots.set_data(xs, ys)
        handover_count[0] += step_handovers
        step_text.set_text(
            f"Step: {frame_counter[0]}\n"
            f"Vehicles: {len(vehicles)}\n"
            f"Handovers: {handover_count[0]}\n"
            f"{'ALL IN RANGE' if all_covered else 'VIOLATION!'}"
        )
        step_text.get_bbox_patch().set_facecolor(
            'lightgreen' if all_covered else 'salmon')
        return [vehicle_dots] + lines + [step_text]

    anim = FuncAnimation(fig, update, frames=ANIMATION_FRAMES,
                         interval=ANIMATION_INTERVAL, blit=False)
    plt.tight_layout()
    plt.show()
    return anim
