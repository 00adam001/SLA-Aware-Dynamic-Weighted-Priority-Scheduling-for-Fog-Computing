# Vehicular Fog Computing Simulation — Project Summary

A Python research simulator for computation offloading from moving vehicles
to a two-tier fog network running on a US-scale geographic footprint.

- Entry point: [main.py](main.py)
- Core package: [sim/](sim/)
- Stack: NetworkX, NumPy, SciPy (cKDTree), scikit-learn (KMeans), OSMnx, Matplotlib, optional GeoPandas

---

## 1. Architecture

Two layers, kept deliberately separate (per the professor's spec):

### Fog layer — Cogentco backbone (Internet Topology Zoo)
- ~78 US nodes loaded from [Cogentco.graphml](Cogentco.graphml)
- Each Zoo node is a *fog core* with a modeled wireless radius `ZOO_FOG_RADIUS_KM = 150 km` (modeling choice, not from Zoo data)
- Inter-fog links come directly from the Zoo graph
- High-degree nodes (top 30 %) get hub-tier CPU + bandwidth; the rest get edge-tier

### Vehicle layer — OpenStreetMap motorways
- Loaded via OSMnx for the configured region (`REGION_NAME = "illinois"`, `REGION_BBOX = (36.97, 42.51, -91.51, -87.02)`)
- Cached on disk as `<region>_highways.graphml`
- Projected into the same metric coordinate system as the Cogentco graph
- Vehicles follow shortest-path routes between random intersections — they never jump Zoo-to-Zoo

### Micro-fog access nodes (gap fill)
- If Zoo disks leave road samples uncovered, supplementary micro-fog nodes (`MICRO_FOG_RADIUS_KM = 5 km`) are greedily planted on uncovered roads
- Each micro-fog node attaches to its nearest Zoo core; requests reaching a micro-fog are forwarded to the parent Zoo for computation

---

## 2. What's implemented

### [main.py](main.py) — orchestration
Six numbered phases (load Cogentco → load roads → coverage test → place micro-fog → build schedulers → spawn vehicles), then the simulation loop, then reporting and visualization.

### [sim/config.py](sim/config.py) — central parameters
All knobs in one place: region bbox, radii, road sample spacing, vehicle count/speed, sim step count, CPU/bandwidth ranges per tier, propagation speed, request rate, class probabilities, VNF chain bounds, deadlines, queue size, visualization settings.

### [sim/topology.py](sim/topology.py) — Cogentco loader + projection
- `_ensure_graphml()` — auto-downloads Cogentco.graphml from Wayback if missing
- `load_cogentco_graph()` — keeps only the US-side connected component, projects lat/lon → metres, rescales to a ~5000 km bounding box, stores projection parameters on the graph object
- `apply_projection()` / `invert_projection()` — forward & inverse map for any external dataset
- `assign_resources()` — heterogeneous CPU, processing rate, bandwidth, and propagation delay per node/edge based on degree
- `cluster_nodes()` — k-means on (degree, betweenness, first-2 Laplacian eigenvectors) for coloring plots

### [sim/city_map.py](sim/city_map.py) — road graph
- `load_road_graph(ref_graph)` — OSMnx download (3 retries with backoff) → cache → project into ref_graph's coordinate system → keep largest weakly-connected component, return a bidirected DiGraph with `length` on each edge
- `get_graph_extents()`, `get_node_positions()`
- `get_road_sample_points(G, spacing)` — samples points every N metres along edges for the coverage test
- `get_random_node()`, `get_random_route()` — shortest-path routes with retry fallback

### [sim/nodes.py](sim/nodes.py) — coverage + placement
- `place_nodes_from_graph()` — extract (N, 2) position array
- `check_road_coverage()` — KD-tree query, supports scalar OR per-node radii arrays
- `place_micro_fog_nodes()` — greedy: pick first uncovered point, plant a node, mark everything in its radius covered, repeat
- `nearest_node()`, `is_in_coverage()` — KD-tree backed (with id-keyed cache)
- Legacy: `place_nodes_kmeans()`, `compute_coverage_radius()`

### [sim/fog_node.py](sim/fog_node.py) — RSU scheduler
- `FogNode` class with dual capacity pool: `C_main = (1-δ)·Cn` for normal traffic, `C_res = δ·Cn` reserved for Emergency (`RESERVED_POOL_RATIO = 0.2`)
- Two-stage admission: time feasibility (`_predicted_finish` ≤ deadline) AND resource availability (CPU pool free OR queue slot < `QUEUE_MAX`, plus bandwidth)
- `admit_with_fallback()` — full flowchart: try primary → iterate immediate graph neighbors → hard reject with reason (`'time'` | `'cpu'`)
- Communication delay computed as transmission (`sr / br`) + propagation (`dist / PROPAGATION_SPEED`)
- `step()` — completes finished requests, frees CPU and bandwidth, dispatches queued requests greedily
- Per-node bandwidth capacity = minimum incident edge bandwidth (bottleneck constraint)
- `create_fog_nodes()` — factory that wires up neighbors and bandwidth

### [sim/vehicles.py](sim/vehicles.py) — mobility
- `Vehicle` class with edge-interpolated movement at `VEHICLE_SPEED` m/s
- Picks a new random shortest-path route when the current one ends
- Tracks `connected_fog_node` for handover detection

### [sim/requests.py](sim/requests.py) — request model (in use)
- `VNF` dataclass-like (`__slots__`) with `cpu_demand` and `max_time`
- `Request` tuple `(Fr, br, ar, sr, κr, Lr)` from the paper; deadline derived from class
- Priority convention: `1 = Emergency, 2 = Safety, 3 = Normal`
- Outcome fields: `accepted`, `rejected_reason`, `start_step`, `finish_step`, `serving_node`, `comm_delay_ms`
- Properties: `queueing_delay`, `processing_delay`, `e2e_delay`, `met_deadline`, `is_critical`
- `generate_requests()` — Bernoulli with `REQUEST_RATE = 0.9`, class draw from `REQUEST_CLASS_PROBS`

### [sim/request_types.py](sim/request_types.py) — named request catalogue (defined but not wired in)
Frozen `@dataclass RequestType` plus 15 named templates (EMERGENCY_SOS, COLLISION_ALERT, LANE_GUIDANCE, NAVIGATION_REROUTING, EV_CHARGER_BOOKING, etc.). Each has realistic CPU/data/deadline/bandwidth/VNF-chain values. Sampling helpers (`sample_request_type`, `sample_random_request_type`) and `summary_table()`. **Not currently imported by main.py or sim/requests.py.**

### [sim/tracker.py](sim/tracker.py) — measurement
- `CoverageTracker.check_step()` — per-step coverage check + handover detection (handover = nearest node changed)
- `track_requests()` + `_request_stats()` — acceptance rate, deadline satisfaction, average E2E/queueing/processing delays, per-class counts, reroute count
- `print_report()` — console summary
- `save_logs()` — writes four CSVs: simulation_summary.csv, step_log.csv, handover_log.csv, request_log.csv

### [sim/visualize.py](sim/visualize.py) — plots & animation
- `plot_final_state()` — geographic plot in real lat/lon on a Natural Earth basemap, Zoo disks + micro-fog disks + roads + vehicles + connection lines, with violation/handover counts
- `run_animated()` — `FuncAnimation` showing vehicles moving on the real road network with live handover/violation counter
- Simulation-coordinate fallbacks if Cogentco graph or geopandas unavailable

---

## 3. Data files in the repo

| File | Purpose |
|------|---------|
| [Cogentco.graphml](Cogentco.graphml) | Source Zoo topology (auto-downloaded if missing) |
| [illinois_highways.graphml](illinois_highways.graphml) | Cached OSMnx motorway network |
| `chicago_roads*.graphml` | Cached OSM extracts at multiple detail levels |
| [opencellid_us.csv](opencellid_us.csv) (~41 MB) | OpenCellID tower dump (used by legacy/exploratory scripts) |
| `ne_110m_admin_1_states_provinces.*`, `ne_states.gpkg`, `illinois_boundary.gpkg` | Natural Earth / state geometries for map backgrounds |
| `fog_nodes_illinois_all.npz` | Pre-computed fog node positions (legacy) |
| [cache/](cache/) | OSMnx HTTP cache directory |
| `.venv/` | Python virtual environment |

---

## 4. Output artifacts

Produced by a run of [main.py](main.py):

- [simulation_summary.csv](simulation_summary.csv) — one-shot KPI table
- [step_log.csv](step_log.csv) — per-step coverage + handovers
- [handover_log.csv](handover_log.csv) — every handover event
- [request_log.csv](request_log.csv) — per-request outcome record
- [fog_network_proof.png](fog_network_proof.png) — final geographic plot
- [chicago_sim.gif](chicago_sim.gif), [chicago_sim_final.png](chicago_sim_final.png) — earlier Chicago run outputs

---

## 5. Legacy / not on the main path

Defined and runnable, but not imported by [main.py](main.py):

- [fog_network_sim.py](fog_network_sim.py) — original single-file simulator
- [record_sim.py](record_sim.py) — earlier recording script
- [sim/opencellid.py](sim/opencellid.py) — OpenCellID tower loader / fog placement experiment
- [sim/plots.py](sim/plots.py) — earlier plotting helpers
- [sim_chicago.py](sim_chicago.py), [plot_chicago.py](plot_chicago.py), [plot_data_only.py](plot_data_only.py), [plot_fog_cover.py](plot_fog_cover.py), [plot_opencellid_chicago.py](plot_opencellid_chicago.py), [plot_road_levels.py](plot_road_levels.py), [plot_towers_compare.py](plot_towers_compare.py) — exploratory Chicago plotting scripts and their `chicago_*.png` outputs
- [simulation_overview.html](simulation_overview.html), [implementation_report.html](implementation_report.html) — generated reports
- [simulation_recording.mp4](simulation_recording.mp4)

---

## 6. Key configuration values (current defaults)

| Parameter | Value |
|-----------|-------|
| REGION_NAME | illinois |
| ZOO_FOG_RADIUS_KM | 150.0 |
| MICRO_FOG_RADIUS_KM | 5.0 |
| ROAD_SAMPLE_SPACING | 5,000 m |
| NUM_VEHICLES | 20 |
| VEHICLE_SPEED | 30 m/s |
| SIM_STEPS | 300 |
| RANDOM_SEED | 42 |
| RESERVED_POOL_RATIO (δ) | 0.2 |
| REQUEST_RATE | 0.9 |
| REQUEST_CLASS_PROBS | (0.1, 0.3, 0.6) |
| DEADLINE_EMERGENCY / SAFETY / NORMAL | 10 / 30 / 100 s |
| QUEUE_MAX | 50 |
| NUM_CLUSTERS | 6 |

---

## 7. Known inconsistencies / things to be aware of

1. **Priority class numbering is inverted between the two request modules.**
   [sim/requests.py](sim/requests.py) uses `1 = Emergency, 3 = Normal`, whereas the newer [sim/request_types.py](sim/request_types.py) uses `3 = Emergency, 1 = Normal`. The two files are not wired together yet, so nothing breaks today — but anything connecting them will need to translate.

2. **`request_types.py` is defined but not imported anywhere.** It looks like an in-progress richer request catalogue. Hooking it into [sim/requests.py:generate_requests](sim/requests.py) would replace the random-VNF-chain generator with named templates.

3. **KD-tree cache in [sim/nodes.py](sim/nodes.py) is keyed on `id(arr)`.** This is fragile (a freed-and-reallocated NumPy array could collide), but current usage holds `all_positions` for the whole run, so it works in practice. Coverage checks sidestep the cache via `_fresh_kdtree`.

4. **Plotting falls back gracefully** if `geopandas` / `geodatasets` are missing, but you get a plain background instead of a US map.
