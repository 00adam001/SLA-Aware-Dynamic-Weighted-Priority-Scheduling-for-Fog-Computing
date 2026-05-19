"""
Internet Topology Zoo loader — loads the Cogentco backbone network
(197 nodes, 245 bidirectional links) and projects geographic coordinates
to a metric (x, y) plane. Performs k-means clustering on graph-theoretic
features (degree, betweenness centrality, spectral embedding).

Reference:
  S. Knight et al., "The Internet Topology Zoo," IEEE JSAC, 2011.
"""

import os
import urllib.request
import networkx as nx
import numpy as np
from sklearn.cluster import KMeans

# ─── GraphML source ───────────────────────────────────
_GRAPHML_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             "Cogentco.graphml")
_WAYBACK_URL = (
    "https://web.archive.org/web/2024id_/"
    "http://www.topology-zoo.org/files/Cogentco.graphml"
)


def _ensure_graphml():
    """Download the Cogentco GraphML if not already present."""
    if os.path.exists(_GRAPHML_FILE):
        return
    print("  Downloading Cogentco.graphml from Internet Topology Zoo …")
    req = urllib.request.Request(_WAYBACK_URL,
                                headers={"User-Agent": "Mozilla/5.0"})
    resp = urllib.request.urlopen(req, timeout=30)
    data = resp.read()
    with open(_GRAPHML_FILE, "wb") as f:
        f.write(data)
    print(f"  Saved {len(data)} bytes -> {_GRAPHML_FILE}")


# ─── Coordinate projection ───────────────────────────

def _haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two (lat, lon) points."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) *
         np.sin(dlon / 2) ** 2)
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# Target simulation area (metres). The raw geographic coordinates are
# normalised so the longest axis fits within this size, preserving the
# graph's relative layout while giving a realistic continental-US-scale area.
TARGET_AREA = 5_000_000  # ~5000 km — matches real continental US scale so 1 sim-m ≈ 1 real-m


def _project_to_meters(lats, lons):
    """
    Project lat/lon to a metric plane and rescale so the topology fits
    inside a TARGET_AREA × TARGET_AREA box (metres).
    Returns (x, y, lat0, lon0, scale, x_min_raw, y_min_raw) so that the
    same projection can be applied to external datasets (e.g. OSMnx roads).
    """
    lat0 = np.mean(lats)
    lon0 = np.mean(lons)
    R = 6_371_000  # Earth radius in metres
    x = R * np.radians(lons - lon0) * np.cos(np.radians(lat0))
    y = R * np.radians(lats - lat0)

    x_min_raw = float(x.min())
    y_min_raw = float(y.min())

    # Rescale to TARGET_AREA keeping aspect ratio
    span = max(x.max() - x.min(), y.max() - y.min())
    scale = TARGET_AREA / span if span > 0 else 1.0
    x = (x - x_min_raw) * scale
    y = (y - y_min_raw) * scale
    return x, y, lat0, lon0, scale, x_min_raw, y_min_raw


def invert_projection(x, y, ref_graph):
    """
    Convert simulation coordinates (x, y) back to geographic (lat, lon).
    Inverse of apply_projection / _project_to_meters.
    Returns (lats, lons) as numpy arrays.
    """
    lat0      = ref_graph.graph['proj_lat0']
    lon0      = ref_graph.graph['proj_lon0']
    scale     = ref_graph.graph['proj_scale']
    x_min_raw = ref_graph.graph['proj_xmin_raw']
    y_min_raw = ref_graph.graph['proj_ymin_raw']

    R = 6_371_000
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_raw = x / scale + x_min_raw
    y_raw = y / scale + y_min_raw
    lons = lon0 + np.degrees(x_raw / (R * np.cos(np.radians(lat0))))
    lats = lat0 + np.degrees(y_raw / R)
    return lats, lons


def apply_projection(lats, lons, ref_graph):
    """
    Project arbitrary lat/lon arrays into the same simulation coordinate
    system used by *ref_graph* (a Cogentco graph returned by
    load_cogentco_graph).  Returns (x, y) in simulation metres.
    """
    lat0      = ref_graph.graph['proj_lat0']
    lon0      = ref_graph.graph['proj_lon0']
    scale     = ref_graph.graph['proj_scale']
    x_min_raw = ref_graph.graph['proj_xmin_raw']
    y_min_raw = ref_graph.graph['proj_ymin_raw']

    R = 6_371_000
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    x = R * np.radians(lons - lon0) * np.cos(np.radians(lat0))
    y = R * np.radians(lats - lat0)
    x = (x - x_min_raw) * scale
    y = (y - y_min_raw) * scale
    return x, y


# ─── Resource assignment ─────────────────────────────

def assign_resources(G, rng=None):
    """
    Assign heterogeneous CPU capacity, processing rate, bandwidth, and
    propagation delay to every node and edge in-place.
    High-degree nodes (top 30% by degree) get hub-tier resources.
    """
    from sim.config import (CPU_HIGH_RANGE, CPU_LOW_RANGE,
                            PROC_RATE_HIGH, PROC_RATE_LOW,
                            BW_HIGH_MBPS, BW_LOW_MBPS,
                            PROPAGATION_SPEED)
    if rng is None:
        rng = np.random.default_rng(42)

    degrees = dict(G.degree())
    deg_threshold = np.percentile(list(degrees.values()), 70)

    for n in G.nodes:
        if degrees[n] >= deg_threshold:
            cpu = float(rng.integers(*CPU_HIGH_RANGE))
            mu  = PROC_RATE_HIGH
        else:
            cpu = float(rng.integers(*CPU_LOW_RANGE))
            mu  = PROC_RATE_LOW
        G.nodes[n]['cpu_capacity'] = cpu
        G.nodes[n]['proc_rate']    = mu

    for u, v, d in G.edges(data=True):
        length = d.get('length', 1000.0)
        G.edges[u, v]['prop_delay_ms'] = (length / PROPAGATION_SPEED) * 1000.0
        if degrees[u] >= deg_threshold or degrees[v] >= deg_threshold:
            bw = float(rng.integers(*BW_HIGH_MBPS))
        else:
            bw = float(rng.integers(*BW_LOW_MBPS))
        G.edges[u, v]['bandwidth_mbps'] = bw

    return G


# ─── Public API ───────────────────────────────────────

def load_cogentco_graph():
    """
    Load the US portion of the Cogentco backbone as a NetworkX DiGraph
    with metric (x, y) coordinates rescaled to TARGET_AREA.

    Only nodes in the contiguous US (longitude < -50) plus any hyperedge
    nodes that bridge US nodes are kept. This yields a single connected
    component of ~78 nodes and ~92 bidirectional links.

    Returns
    -------
    G : nx.DiGraph
        Bidirectional graph. Every node has 'x', 'y' (metres),
        'Latitude', 'Longitude', and 'label' attributes.
    """
    _ensure_graphml()
    raw = nx.read_graphml(_GRAPHML_FILE)

    # ── Identify US nodes (lon < -50) ─────────────────
    us_nodes = set()
    lats_known, lons_known = {}, {}
    for n, d in raw.nodes(data=True):
        if "Latitude" in d and "Longitude" in d:
            lats_known[n] = float(d["Latitude"])
            lons_known[n] = float(d["Longitude"])
            if lons_known[n] < -50:
                us_nodes.add(n)

    # Find largest connected US component
    us_sub = raw.subgraph(us_nodes)
    biggest = max(nx.connected_components(us_sub), key=len)

    # Add hyperedge nodes (no coords) that bridge US nodes
    for n in raw.nodes:
        if n not in lats_known:
            nbrs = set(raw.neighbors(n))
            if len(nbrs & biggest) >= 2:
                biggest = biggest | {n}
                # Assign coords from US neighbours
                us_nbrs = [nb for nb in raw.neighbors(n) if nb in lats_known]
                if us_nbrs:
                    lats_known[n] = np.mean([lats_known[nb] for nb in us_nbrs])
                    lons_known[n] = np.mean([lons_known[nb] for nb in us_nbrs])

    # Extract subgraph
    raw = raw.subgraph(biggest).copy()

    # Project to metric plane
    ordered_nodes = list(raw.nodes)
    lat_arr = np.array([lats_known[n] for n in ordered_nodes])
    lon_arr = np.array([lons_known[n] for n in ordered_nodes])
    x_arr, y_arr, lat0, lon0, scale, x_min_raw, y_min_raw = \
        _project_to_meters(lat_arr, lon_arr)

    # Build directed graph with integer node IDs
    G = nx.DiGraph()
    # Store projection params so external datasets can use the same coordinate system
    G.graph['proj_lat0']    = lat0
    G.graph['proj_lon0']    = lon0
    G.graph['proj_scale']   = scale
    G.graph['proj_xmin_raw'] = x_min_raw
    G.graph['proj_ymin_raw'] = y_min_raw

    old_to_new = {}
    for i, n in enumerate(ordered_nodes):
        old_to_new[n] = i
        label = raw.nodes[n].get("label", str(n))
        G.add_node(i, x=float(x_arr[i]), y=float(y_arr[i]),
                   Latitude=lats_known[n], Longitude=lons_known[n],
                   label=label)

    for u, v, d in raw.edges(data=True):
        uid, vid = old_to_new[u], old_to_new[v]
        dx = G.nodes[uid]["x"] - G.nodes[vid]["x"]
        dy = G.nodes[uid]["y"] - G.nodes[vid]["y"]
        length = np.sqrt(dx**2 + dy**2)
        G.add_edge(uid, vid, length=length)
        G.add_edge(vid, uid, length=length)  # bidirectional

    print(f"  Cogentco US backbone: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} directed edges")
    return G


def cluster_nodes(G, n_clusters, seed=42):
    """
    Partition the topology into *n_clusters* geographic clusters using
    k-means on graph-theoretic features: node degree, betweenness
    centrality, and the first two spectral-embedding dimensions.

    Returns
    -------
    labels : np.ndarray of shape (N,)  — cluster ID for each node
    centres : np.ndarray of shape (n_clusters, 2) — (x, y) cluster centres
    """
    undirected = G.to_undirected()

    # Feature 1: degree
    deg = np.array([undirected.degree(n) for n in sorted(G.nodes)],
                   dtype=float)

    # Feature 2: betweenness centrality
    bc = nx.betweenness_centrality(undirected)
    bc_arr = np.array([bc[n] for n in sorted(G.nodes)])

    # Feature 3-4: spectral embedding (first 2 eigenvectors of Laplacian)
    L = nx.laplacian_matrix(undirected).toarray().astype(float)
    eigvals, eigvecs = np.linalg.eigh(L)
    # skip first (trivial) eigenvector
    spec = eigvecs[:, 1:3]

    # Combine and normalise features
    features = np.column_stack([deg, bc_arr, spec])
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-9)

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(features)

    # Cluster centres in (x, y) space
    positions = np.array([[G.nodes[n]["x"], G.nodes[n]["y"]]
                          for n in sorted(G.nodes)])
    centres = np.array([positions[labels == k].mean(axis=0)
                        for k in range(n_clusters)])

    print(f"  Clustered {G.number_of_nodes()} nodes into {n_clusters} zones")
    sizes = [int(np.sum(labels == k)) for k in range(n_clusters)]
    print(f"  Cluster sizes: {sizes}")

    return labels, centres
