"""
Fog node graph from OpenCelliD LTE tower data.

255 K+ US LTE towers (MCC 310/311/312) are clustered into NUM_FOG_NODES
zones using Mini-Batch K-Means.  Each cluster centroid becomes a fog node;
the cluster's median LTE `range` value becomes its raw coverage radius.
Radii are then normalised to simulation scale around the auto-computed
base_radius, preserving relative heterogeneity.

A K-nearest-neighbour graph (k = 5) connects adjacent fog nodes to model
backhaul links between neighbouring base stations.

Dataset:
  OpenCelliD Project — Unwired Labs.
  "OpenCelliD: World's largest open database of cell towers."
  https://opencellid.org  |  License: CC BY-SA 4.0

Download instructions (one-time):
  1. Register free at https://opencellid.org/downloads.php
  2. Download the CSV for United States (MCC 310 / 311 / 312)
     or the full global CSV (filtered automatically to US LTE).
  3. Save the file as:  <project_root>/opencellid_us.csv
"""

import os
import pickle
import numpy as np
import networkx as nx

_DEFAULT_RANGE_M  = 5_000.0   # fallback when a cluster has no range data
_KNN_K            = 5         # neighbours per fog node in backhaul graph

_CACHE_DIR = os.path.dirname(os.path.dirname(__file__))   # project root


def _cache_path(n_nodes: int) -> str:
    from sim.config import REGION_NAME
    return os.path.join(_CACHE_DIR, f"fog_nodes_{REGION_NAME}_{n_nodes}.pkl")


def _all_towers_cache_path() -> str:
    from sim.config import REGION_NAME
    return os.path.join(_CACHE_DIR, f"fog_nodes_{REGION_NAME}_all.npz")


# ── CSV columns (no header row in OpenCelliD export) ──────────────────────────
_COLS = ["radio", "mcc", "net", "area", "cell", "unit",
         "lon", "lat", "range", "samples",
         "changeable", "created", "updated", "averageSignal"]


def load_opencellid_graph(opencellid_file: str,
                          n_nodes: int = 500,
                          rng_seed: int = 42) -> nx.DiGraph:
    """
    Build a fog-node NetworkX DiGraph from OpenCelliD LTE data.

    Algorithm
    ---------
    1. Load CSV, keep US LTE towers (MCC 310-312) with valid range / samples.
    2. Mini-Batch K-Means clusters the tower lat/lon into *n_nodes* groups.
    3. Each centroid = fog node position; median cluster range = raw radius.
    4. Project centroids to simulation metres (same equirectangular projection
       used by the road graph so both coordinate systems are aligned).
    5. Connect nodes with a KNN graph (k=5) to model backhaul links.
    6. Cache the result to fog_nodes_opencellid_{n_nodes}.pkl.

    Returns
    -------
    G : nx.DiGraph
        Node attributes: x, y (sim m), Latitude, Longitude, label,
                         raw_range_m (real metres, pre-normalisation).
        Graph attributes: proj_lat0, proj_lon0, proj_scale,
                          proj_xmin_raw, proj_ymin_raw.
    """
    cache = _cache_path(n_nodes)
    if os.path.exists(cache):
        print(f"  Loading cached OpenCelliD fog graph "
              f"({n_nodes} nodes) from {os.path.basename(cache)} …")
        with open(cache, "rb") as f:
            return pickle.load(f)

    if not os.path.exists(opencellid_file):
        raise FileNotFoundError(
            f"\nOpenCelliD file not found: {opencellid_file}\n"
            "Download from https://opencellid.org/downloads.php\n"
            "and save as opencellid_us.csv in the project root."
        )

    # ── Load & filter ─────────────────────────────────────────────────────────
    from sim.config import REGION_BBOX, REGION_NAME
    lat_min, lat_max, lon_min, lon_max = REGION_BBOX

    print(f"  Loading OpenCelliD towers from "
          f"{os.path.basename(opencellid_file)} ({REGION_NAME}) …")
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas required: pip install pandas")

    df = pd.read_csv(
        opencellid_file,
        header=None, names=_COLS,
        usecols=["radio", "mcc", "lon", "lat", "range", "samples"],
        low_memory=False,
    )
    df = df[
        (df["radio"] == "LTE") &
        (df["mcc"].isin([310, 311, 312])) &
        (df["lat"]  >= lat_min) & (df["lat"]  <= lat_max) &
        (df["lon"]  >= lon_min) & (df["lon"]  <= lon_max) &
        (df["range"]   > 100) & (df["range"] < 50_000) &
        (df["samples"] >= 3)
    ].reset_index(drop=True)
    print(f"  {len(df):,} valid LTE towers in region after filtering")

    # ── K-Means clustering ────────────────────────────────────────────────────
    from sklearn.cluster import MiniBatchKMeans
    coords = df[["lat", "lon"]].values.astype(float)
    print(f"  Clustering into {n_nodes} fog zones (Mini-Batch K-Means) …")
    km = MiniBatchKMeans(n_clusters=n_nodes, random_state=rng_seed,
                         n_init=5, batch_size=10_000)
    labels = km.fit_predict(coords)
    centroids = km.cluster_centers_          # (n_nodes, 2)  [lat, lon]

    ranges_arr = df["range"].values.astype(float)
    raw_ranges = np.array([
        float(np.median(ranges_arr[labels == i]))
        if np.any(labels == i) else _DEFAULT_RANGE_M
        for i in range(n_nodes)
    ])

    # ── Project to simulation metres ──────────────────────────────────────────
    from sim.topology import _project_to_meters
    lats = centroids[:, 0]
    lons = centroids[:, 1]
    x_arr, y_arr, lat0, lon0, scale, x_min_raw, y_min_raw = \
        _project_to_meters(lats, lons)

    # ── Build graph ───────────────────────────────────────────────────────────
    G = nx.DiGraph()
    G.graph["proj_lat0"]    = lat0
    G.graph["proj_lon0"]    = lon0
    G.graph["proj_scale"]   = scale
    G.graph["proj_xmin_raw"] = x_min_raw
    G.graph["proj_ymin_raw"] = y_min_raw

    for i in range(n_nodes):
        G.add_node(i,
                   x=float(x_arr[i]),    y=float(y_arr[i]),
                   Latitude=float(lats[i]), Longitude=float(lons[i]),
                   label=f"LTE_{i}",
                   raw_range_m=float(raw_ranges[i]))

    # KNN edges (backhaul links between adjacent base stations)
    positions = np.column_stack([x_arr, y_arr])
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=_KNN_K + 1).fit(positions)
    _, indices = nbrs.kneighbors(positions)

    for i in range(n_nodes):
        for j in indices[i, 1:]:         # skip self (index 0)
            if not G.has_edge(i, j):
                dx = x_arr[i] - x_arr[j]
                dy = y_arr[i] - y_arr[j]
                length = float(np.sqrt(dx ** 2 + dy ** 2))
                G.add_edge(i, int(j), length=length)
                G.add_edge(int(j), i, length=length)

    print(f"  OpenCelliD fog graph: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} directed edges")

    with open(cache, "wb") as f:
        pickle.dump(G, f)
    print(f"  Cached to {os.path.basename(cache)}")
    return G


def load_all_towers_graph(opencellid_file: str, rng_seed: int = 42) -> nx.DiGraph:
    """
    Build a fog-node graph using every valid LTE tower in the configured
    region as a fog node (no clustering).

    Uses a cached .npz of node arrays so graph construction only runs once.
    KNN topology (k=5) connects each tower to its 5 nearest neighbours.

    Returns the same DiGraph structure as load_opencellid_graph().
    """
    from sim.config import REGION_BBOX, REGION_NAME
    lat_min, lat_max, lon_min, lon_max = REGION_BBOX
    cache = _all_towers_cache_path()

    if os.path.exists(cache):
        print(f"  Loading cached {REGION_NAME} all-towers fog graph …")
        data = np.load(cache)
        return _build_graph_from_arrays(
            data["lats"], data["lons"],
            data["raw_ranges"], data["neighbor_idx"],
        )

    if not os.path.exists(opencellid_file):
        raise FileNotFoundError(
            f"\nOpenCelliD file not found: {opencellid_file}\n"
            "Download from https://opencellid.org/downloads.php"
        )

    print(f"  Loading OpenCelliD towers ({REGION_NAME}) …")
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas required: pip install pandas")

    df = pd.read_csv(
        opencellid_file,
        header=None, names=_COLS,
        usecols=["radio", "mcc", "lon", "lat", "range", "samples"],
        low_memory=False,
    )
    df = df[
        (df["radio"] == "LTE") &
        (df["mcc"].isin([310, 311, 312])) &
        (df["lat"]  >= lat_min) & (df["lat"]  <= lat_max) &
        (df["lon"]  >= lon_min) & (df["lon"]  <= lon_max) &
        (df["range"]   > 100) & (df["range"] < 50_000) &
        (df["samples"] >= 3)
    ].reset_index(drop=True)
    print(f"  {len(df):,} valid LTE towers in {REGION_NAME}")

    lats       = df["lat"].values.astype(float)
    lons       = df["lon"].values.astype(float)
    raw_ranges = df["range"].values.astype(float)

    from sim.topology import _project_to_meters
    x_arr, y_arr, lat0, lon0, scale, x_min_raw, y_min_raw = \
        _project_to_meters(lats, lons)

    print(f"  Building KNN graph (k={_KNN_K}) for {len(lats):,} towers …")
    positions = np.column_stack([x_arr, y_arr])
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=_KNN_K + 1, algorithm="ball_tree").fit(positions)
    _, neighbor_idx = nbrs.kneighbors(positions)
    neighbor_idx = neighbor_idx[:, 1:].astype(np.int32)   # drop self, shape (N, k)

    np.savez_compressed(
        cache,
        lats=lats, lons=lons, raw_ranges=raw_ranges,
        neighbor_idx=neighbor_idx,
    )
    print(f"  Cached to {os.path.basename(cache)}")

    return _build_graph_from_arrays(lats, lons, raw_ranges, neighbor_idx)


def _build_graph_from_arrays(lats, lons, raw_ranges, neighbor_idx):
    """Reconstruct the NetworkX DiGraph from pre-computed arrays.
    Projection is recomputed from current TARGET_AREA so scale changes are
    automatically picked up without invalidating the KNN cache.
    """
    from sim.topology import _project_to_meters

    n = len(lats)
    x_arr, y_arr, lat0, lon0, scale, x_min_raw, y_min_raw = \
        _project_to_meters(lats, lons)

    G = nx.DiGraph()
    G.graph["proj_lat0"]     = float(lat0)
    G.graph["proj_lon0"]     = float(lon0)
    G.graph["proj_scale"]    = float(scale)
    G.graph["proj_xmin_raw"] = float(x_min_raw)
    G.graph["proj_ymin_raw"] = float(y_min_raw)

    print(f"  Adding {n:,} nodes to graph …")
    node_data = [
        (i, {"x": float(x_arr[i]), "y": float(y_arr[i]),
             "Latitude": float(lats[i]), "Longitude": float(lons[i]),
             "label": f"LTE_{i}", "raw_range_m": float(raw_ranges[i])})
        for i in range(n)
    ]
    G.add_nodes_from(node_data)

    print(f"  Adding {n * _KNN_K:,} edges …")
    edges = []
    for i in range(n):
        xi, yi = x_arr[i], y_arr[i]
        for j in neighbor_idx[i]:
            j = int(j)
            dx = xi - x_arr[j]
            dy = yi - y_arr[j]
            length = float(np.sqrt(dx * dx + dy * dy))
            edges.append((i, j, {"length": length}))
            edges.append((j, i, {"length": length}))
    G.add_edges_from(edges)

    print(f"  All-towers fog graph: {G.number_of_nodes():,} nodes, "
          f"{G.number_of_edges():,} directed edges")
    return G


def compute_node_radii(G: nx.DiGraph) -> np.ndarray:
    """
    Convert the raw OpenCelliD LTE range (real metres) for each node into
    simulation metres using the graph's projection scale factor.

    sim_radius[i] = raw_range_m[i] * proj_scale

    Returns
    -------
    radii : np.ndarray of shape (N,)
    """
    scale = G.graph['proj_scale']
    nodes_sorted = sorted(G.nodes)
    raw = np.array([G.nodes[n]["raw_range_m"] for n in nodes_sorted])
    sim_radii = raw * scale
    _print_radius_stats(sim_radii)
    return sim_radii


def _print_radius_stats(radii: np.ndarray):
    print(f"  Coverage radii (sim m) — "
          f"min: {radii.min():.0f}  "
          f"max: {radii.max():.0f}  "
          f"mean: {radii.mean():.0f}  "
          f"std: {radii.std():.0f}")
