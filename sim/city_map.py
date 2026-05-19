"""
Network graph loaders.

Fog layer  — load_city_graph() returns the Cogentco Zoo backbone as the fog
             node graph.  Zoo nodes are the fog *core* nodes; inter-fog links
             come from the Zoo topology.  Service radii are NOT in the Zoo
             data — they are a modeling choice set in sim/config.py.

Road layer — load_road_graph(ref_graph) fetches the OSM motorway network for
             the configured region and projects it into the same simulation
             coordinate system as the fog graph.  Vehicles travel on this
             graph; they never move directly between Zoo nodes.

References:
  Zoo topology — S. Knight et al., "The Internet Topology Zoo," IEEE JSAC, 2011.
  Road network — G. Boeing, "OSMnx," Computers, Environment and Urban Systems, 2017.
"""

import os
import networkx as nx
import numpy as np


def _highway_file():
    from sim.config import REGION_NAME
    return os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        f"{REGION_NAME}_highways.graphml")


# ── Fog layer ─────────────────────────────────────────

def load_city_graph():
    """
    Load and return the Cogentco Zoo backbone as the fog node graph.

    The returned graph has integer node IDs and per-node attributes:
      'x', 'y'       — position in simulation metres
      'Latitude', 'Longitude' — original geographic coordinates
      'label'        — city name from the Zoo file

    Projection parameters are stored in G.graph so that load_road_graph()
    can project road coordinates into the same space.
    """
    from sim.topology import load_cogentco_graph
    return load_cogentco_graph()


# ── Road layer ────────────────────────────────────────

def _download_region_highways(ox):
    """Download the motorway network for the configured region via OSMnx."""
    from sim.config import REGION_BBOX, REGION_NAME
    lat_min, lat_max, lon_min, lon_max = REGION_BBOX

    print(f"  Downloading {REGION_NAME} highway network …")
    ox.settings.max_query_area_size = 25e12
    for attempt in range(3):
        try:
            G = ox.graph_from_bbox(
                bbox=(lon_min, lat_min, lon_max, lat_max),
                custom_filter='["highway"="motorway"]',
                simplify=True,
                retain_all=False,
            )
            print(f"  Downloaded: {G.number_of_nodes()} nodes, "
                  f"{G.number_of_edges()} edges")
            return G
        except Exception as exc:
            if attempt < 2:
                import time
                print(f"  Attempt {attempt + 1} failed ({type(exc).__name__}), "
                      f"retrying in 15 s …")
                time.sleep(15)
            else:
                raise RuntimeError(
                    f"Could not download highway data for region.") from exc


def load_road_graph(ref_graph):
    """
    Load the region motorway network from OpenStreetMap (via OSMnx) and
    project it into the same simulation coordinate system as *ref_graph*
    (i.e. the Cogentco fog graph returned by load_city_graph()).

    Cached to <region>_highways.graphml after first download.

    Returns a NetworkX DiGraph with:
      'x', 'y'    — position in simulation metres (per node)
      'length'    — edge length in simulation metres
    """
    from sim.config import REGION_NAME
    try:
        import osmnx as ox
    except ImportError:
        raise ImportError("osmnx required: pip install osmnx")

    from sim.topology import apply_projection
    highway_file = _highway_file()

    if os.path.exists(highway_file):
        print(f"  Loading cached {REGION_NAME} highway graph …")
        raw = ox.load_graphml(highway_file)
    else:
        raw = _download_region_highways(ox)
        ox.save_graphml(raw, highway_file)
        print(f"  Cached to {highway_file}")

    osmids   = list(raw.nodes)
    lats_arr = np.array([float(raw.nodes[n]['y']) for n in osmids])
    lons_arr = np.array([float(raw.nodes[n]['x']) for n in osmids])

    # Keep only nodes within the contiguous US bounding box.
    in_us = ((lats_arr >= 24.0) & (lats_arr <= 50.0) &
             (lons_arr >= -125.0) & (lons_arr <= -66.0))
    osmids   = [osmids[i] for i in range(len(osmids)) if in_us[i]]
    lats_arr = lats_arr[in_us]
    lons_arr = lons_arr[in_us]

    # Project into the same coordinate system as the fog graph.
    xs, ys = apply_projection(lats_arr, lons_arr, ref_graph)

    osmid_to_int = {osm: i for i, osm in enumerate(osmids)}
    G = nx.DiGraph()
    for i in range(len(osmids)):
        G.add_node(i, x=float(xs[i]), y=float(ys[i]))

    for u, v, _ in raw.edges(data=True):
        if u not in osmid_to_int or v not in osmid_to_int:
            continue
        uid, vid = osmid_to_int[u], osmid_to_int[v]
        dx = G.nodes[uid]['x'] - G.nodes[vid]['x']
        dy = G.nodes[uid]['y'] - G.nodes[vid]['y']
        length = float(np.sqrt(dx ** 2 + dy ** 2))
        if length < 1e-6:
            continue
        G.add_edge(uid, vid, length=length)
        G.add_edge(vid, uid, length=length)

    if G.number_of_nodes() > 0:
        largest = max(nx.weakly_connected_components(G), key=len)
        G = G.subgraph(largest).copy()
        mapping = {old: new for new, old in enumerate(sorted(G.nodes))}
        G = nx.relabel_nodes(G, mapping)

    print(f"  Road graph: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} directed edges")
    return G


# ── Utility helpers ───────────────────────────────────

def get_graph_extents(G):
    """Return (x_min, x_max, y_min, y_max) in simulation metres."""
    xs = [G.nodes[n]['x'] for n in G.nodes]
    ys = [G.nodes[n]['y'] for n in G.nodes]
    return min(xs), max(xs), min(ys), max(ys)


def get_node_positions(G):
    """Return {node_id: (x, y)} for all nodes."""
    return {n: (G.nodes[n]['x'], G.nodes[n]['y']) for n in G.nodes}


def get_road_sample_points(G, spacing=5_000):
    """
    Sample points along every road edge at *spacing* metres apart.
    Returns a numpy array of shape (M, 2).
    Used for the road coverage test.
    """
    positions  = get_node_positions(G)
    points     = set()
    seen_edges = set()
    for u, v in G.edges():
        key = (min(u, v), max(u, v))
        if key in seen_edges:
            continue
        seen_edges.add(key)
        p1  = np.array(positions[u])
        p2  = np.array(positions[v])
        seg = float(np.linalg.norm(p2 - p1))
        if seg < 1e-6:
            points.add(tuple(p1))
            continue
        n_pts = max(2, int(np.ceil(seg / spacing)))
        for t in np.linspace(0, 1, n_pts):
            pt = p1 + t * (p2 - p1)
            points.add((round(pt[0], 1), round(pt[1], 1)))
    return np.array(list(points), dtype=float)


def get_random_node(G, rng=None):
    """Pick a random node from *G*."""
    if rng is None:
        rng = np.random.default_rng()
    node_list = list(G.nodes)
    return node_list[rng.integers(len(node_list))]


def get_random_route(G, origin, rng=None):
    """
    Return a shortest-path route from *origin* to a random destination.
    Retries up to 10 times if no path is found.
    """
    if rng is None:
        rng = np.random.default_rng()
    for _ in range(10):
        dest = get_random_node(G, rng)
        if dest != origin:
            try:
                route = nx.shortest_path(G, origin, dest, weight="length")
                if len(route) > 1:
                    return route
            except nx.NetworkXNoPath:
                continue
    neighbors = list(G.successors(origin))
    if neighbors:
        return [origin, neighbors[rng.integers(len(neighbors))]]
    return [origin]
