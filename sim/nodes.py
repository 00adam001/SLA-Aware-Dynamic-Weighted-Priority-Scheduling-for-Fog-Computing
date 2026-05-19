"""
Fog node spatial indexing, coverage checking, and micro-fog placement.

Two tiers of fog nodes:
  Zoo core nodes   — Cogentco backbone nodes with a large service radius
                     (our modeling choice, e.g. 150 km).
  Micro-fog nodes  — Supplementary access nodes placed on uncovered road
                     segments.  Small radius (e.g. 5 km); they attach to
                     the nearest Zoo core for computation.

Uses a KD-tree for all O(log N) nearest-node and ball-query operations.
"""

import numpy as np

# Module-level KD-tree cache — rebuilt only when a new array is passed.
_kdtree_cache_id  = None
_kdtree_cache_obj = None


def _get_kdtree(nodes):
    global _kdtree_cache_id, _kdtree_cache_obj
    arr = np.asarray(nodes)
    if _kdtree_cache_id != id(arr) or _kdtree_cache_id is None:
        from scipy.spatial import cKDTree
        _kdtree_cache_obj = cKDTree(arr)
        _kdtree_cache_id  = id(arr)
    return _kdtree_cache_obj


def _fresh_kdtree(nodes):
    """Build a KD-tree without touching the module-level cache."""
    from scipy.spatial import cKDTree
    return cKDTree(np.asarray(nodes, dtype=float))


# ── Extraction ────────────────────────────────────────

def place_nodes_from_graph(G):
    """
    Extract fog node positions from a NetworkX graph.
    Returns numpy array of shape (N, 2) ordered by node ID.
    """
    return np.array([[G.nodes[n]['x'], G.nodes[n]['y']]
                     for n in sorted(G.nodes)], dtype=float)


# ── Coverage checking ─────────────────────────────────

def check_road_coverage(road_sample_points, fog_positions, radius_m):
    """
    Test what fraction of road sample points lie within the fog disk union.

    Parameters
    ----------
    road_sample_points : array-like, shape (M, 2)
        Points sampled along road edges (simulation metres).
    fog_positions : array-like, shape (N, 2)
        Fog node positions (simulation metres).
    radius_m : float or array-like of shape (N,)
        Service radius per fog node (simulation metres).
        Pass a scalar for uniform radius.

    Returns
    -------
    fraction : float
        Fraction of road points covered (0.0 – 1.0).
    uncovered : ndarray, shape (K, 2)
        The road sample points not covered by any fog disk.
    """
    pts     = np.asarray(road_sample_points, dtype=float)
    fog_arr = np.asarray(fog_positions, dtype=float)

    scalar_r = np.isscalar(radius_m)
    radii    = None if scalar_r else np.asarray(radius_m, dtype=float)

    if scalar_r:
        # Fast path: uniform radius — single query per point.
        tree    = _fresh_kdtree(fog_arr)
        dists, _ = tree.query(pts)
        covered  = dists <= float(radius_m)
    else:
        # Per-node radii: ball-query with max radius, then check individually.
        max_r   = float(radii.max())
        tree    = _fresh_kdtree(fog_arr)
        covered = np.zeros(len(pts), dtype=bool)
        for i, pt in enumerate(pts):
            for idx in tree.query_ball_point(pt, max_r):
                dx = fog_arr[idx, 0] - pt[0]
                dy = fog_arr[idx, 1] - pt[1]
                if dx * dx + dy * dy <= radii[idx] ** 2:
                    covered[i] = True
                    break

    fraction  = float(np.sum(covered)) / len(pts) if len(pts) > 0 else 1.0
    uncovered = pts[~covered]
    return fraction, uncovered


# ── Micro-fog placement ───────────────────────────────

def place_micro_fog_nodes(uncovered_points, zoo_positions, access_radius_m):
    """
    Greedily place the minimum number of micro-fog access nodes so that
    every uncovered road point is within *access_radius_m* of at least one
    new node.  Each micro-fog node is attached to its nearest Zoo core node.

    Algorithm: repeatedly pick the first remaining uncovered point, plant a
    micro-fog node there, mark all points now covered, repeat.

    Parameters
    ----------
    uncovered_points : array-like, shape (M, 2)
        Road sample points not yet covered by Zoo disks.
    zoo_positions : array-like, shape (N, 2)
        Positions of Zoo core fog nodes.
    access_radius_m : float
        Wireless service radius for each micro-fog node (metres).

    Returns
    -------
    micro_positions : ndarray, shape (K, 2)
        Positions of placed micro-fog nodes.
    attached_zoo_ids : list of int
        For each micro-fog node, the index of its nearest Zoo core node.
    """
    pts = np.asarray(uncovered_points, dtype=float)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=float), []

    zoo_arr  = np.asarray(zoo_positions, dtype=float)
    zoo_tree = _fresh_kdtree(zoo_arr)
    pts_tree = _fresh_kdtree(pts)

    covered          = np.zeros(len(pts), dtype=bool)
    micro_positions  = []
    attached_zoo_ids = []

    while not np.all(covered):
        # Plant node at the first still-uncovered point.
        uncov_idxs = np.where(~covered)[0]
        pos = pts[uncov_idxs[0]]

        micro_positions.append(pos.tolist())

        # Nearest Zoo core for this micro-fog node.
        _, zoo_idx = zoo_tree.query(pos)
        attached_zoo_ids.append(int(zoo_idx))

        # Mark all road points now covered by this new micro-fog disk.
        newly = pts_tree.query_ball_point(pos, access_radius_m)
        covered[newly] = True

    if not micro_positions:
        return np.empty((0, 2), dtype=float), []
    return np.array(micro_positions, dtype=float), attached_zoo_ids


# ── Nearest-node queries ──────────────────────────────

def nearest_node(point, nodes):
    """Return (index, distance) of the nearest fog node to *point*."""
    tree = _get_kdtree(nodes)
    dist, idx = tree.query(point)
    return int(idx), float(dist)


def is_in_coverage(point, nodes, radii):
    """
    Check whether *point* is within the service radius of at least one node.

    Parameters
    ----------
    radii : scalar or 1-D array
        Uniform scalar or per-node radius array (metres).
    """
    fog_arr = np.asarray(nodes, dtype=float)
    r_arr   = (np.full(len(fog_arr), float(radii))
               if np.isscalar(radii) else np.asarray(radii, dtype=float))
    max_r   = float(r_arr.max())
    tree    = _get_kdtree(fog_arr)
    for idx in tree.query_ball_point(point, max_r):
        dx = fog_arr[idx, 0] - point[0]
        dy = fog_arr[idx, 1] - point[1]
        if dx * dx + dy * dy <= r_arr[idx] ** 2:
            return True
    return False


# ── Legacy helpers (kept for backward compatibility) ──

def place_nodes_kmeans(road_points, num_nodes, max_iter=100):
    """K-means fog node placement on road intersection points."""
    rng      = np.random.default_rng(42)
    points   = np.asarray(road_points, dtype=float)
    idx      = rng.choice(len(points), size=num_nodes, replace=False)
    centroids = points[idx].copy()

    for _ in range(max_iter):
        dists  = np.sqrt(((points[:, None] - centroids[None]) ** 2).sum(axis=2))
        labels = np.argmin(dists, axis=1)
        new_c  = np.array([points[labels == k].mean(axis=0)
                           if np.any(labels == k) else centroids[k]
                           for k in range(num_nodes)])
        if np.allclose(centroids, new_c, atol=1e-3):
            break
        centroids = new_c
    return centroids


def compute_coverage_radius(fog_nodes, road_points, margin=1.15):
    """Minimum uniform radius to cover all road points (with margin)."""
    tree     = _fresh_kdtree(np.asarray(fog_nodes))
    dists, _ = tree.query(np.asarray(road_points))
    return float(dists.max() * margin)
