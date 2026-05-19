# SLA-Aware Dynamic Weighted Priority Scheduling for Fog Computing

A Python research simulator for **Vehicular Fog Computing** — computation
offloading from moving vehicles to a two-tier fog network (Cogentco
Internet Topology Zoo backbone + OSM road network) on a US-scale
geographic footprint.

For an in-depth walkthrough of the architecture and implementation, see
[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md).

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (use source .venv/bin/activate on *nix)
pip install networkx numpy scipy scikit-learn osmnx matplotlib geopandas geodatasets
python main.py
```

The first run downloads `Cogentco.graphml` (if missing) and the OSM motorway
graph for the configured region; both are cached locally.

---

## Directory structure

```
Research_4-5-2026/
├── main.py                         # Entry point — orchestrates the 6-phase simulation
├── PROJECT_SUMMARY.md              # Deep-dive architecture & implementation notes
├── README.md                       # This file
├── .gitignore
│
├── sim/                            # Core simulation package (everything main.py imports)
│   ├── __init__.py
│   ├── config.py                   # All tunable parameters (radii, vehicle count, deadlines, …)
│   ├── topology.py                 # Cogentco Zoo loader + lat/lon ↔ metric projection + k-means
│   ├── city_map.py                 # OSMnx road graph loader + road-sample point generator
│   ├── nodes.py                    # KD-tree coverage check + greedy micro-fog placement
│   ├── fog_node.py                 # FogNode RSU scheduler (dual pool + neighbor fallback)
│   ├── vehicles.py                 # Vehicle class — edge-interpolated movement on road graph
│   ├── requests.py                 # Request model (VNF chains, Bernoulli generation)
│   ├── request_types.py            # Named request-type catalogue (not yet wired into requests.py)
│   ├── tracker.py                  # Coverage + handover tracking, request stats, CSV logging
│   ├── visualize.py                # Geographic plot + live animation on US basemap
│   ├── plots.py                    # Legacy plotting helpers (not used by main.py)
│   └── opencellid.py               # Legacy OpenCellID tower experiment (not used by main.py)
│
├── Cogentco.graphml                # Internet Topology Zoo backbone (~78 US nodes)
├── illinois_highways.graphml       # Cached OSMnx motorway network for Illinois
├── chicago_roads.graphml           # Cached Chicago OSM road graphs at increasing detail
├── chicago_roads_l2.graphml        #   (l2, l3, l4 — used by legacy Chicago plot scripts)
├── chicago_roads_l3.graphml
├── chicago_roads_l4.graphml        # ~70 MB (above GitHub's 50 MB soft limit but still pushable)
├── fog_nodes_illinois_all.npz      # Pre-computed fog node positions (legacy)
│
├── illinois_boundary.gpkg          # Illinois state polygon
├── ne_states.gpkg                  # Natural Earth state polygons
├── ne_110m_admin_1_states_provinces.* # Natural Earth shapefile bundle (basemap)
│
├── opencellid_us.csv               # OpenCellID tower dump used by legacy scripts (~41 MB)
│
├── fog_network_sim.py              # Original single-file simulator (legacy, pre-refactor)
├── record_sim.py                   # Earlier recording script (legacy)
├── sim_chicago.py                  # Chicago-specific run script (legacy)
├── plot_chicago.py                 # Chicago plotting helper (legacy)
├── plot_data_only.py
├── plot_fog_cover.py
├── plot_opencellid_chicago.py
├── plot_road_levels.py
├── plot_towers_compare.py
│
├── simulation_summary.csv          # Run outputs — KPI table
├── step_log.csv                    #              per-step coverage + handovers
├── handover_log.csv                #              every handover event
├── request_log.csv                 #              per-request outcome
├── fog_network_proof.png           # Final geographic plot from a run
├── chicago_*.png                   # Chicago exploratory plots
├── plot_*.png                      # Other generated plots
├── chicago_sim.gif                 # Animated Chicago run
├── simulation_recording.mp4
├── simulation_overview.html        # Generated HTML report
└── implementation_report.html
```

---

## What each file contains

### Active simulation modules (imported by `main.py`)

| File | Responsibility |
|------|----------------|
| [main.py](main.py) | Six-phase orchestrator: load Cogentco → load roads → coverage test → place micro-fog → build schedulers → spawn vehicles → run 300-step simulation loop → save logs and plots. |
| [sim/config.py](sim/config.py) | Single source of truth for every parameter: region bbox, fog radii (Zoo 150 km, micro 5 km), vehicle count (20), speed (30 m/s), step count (300), seed (42), CPU/bandwidth ranges, request rate (0.9), class probabilities (0.1/0.3/0.6 for Emergency/Safety/Normal), deadlines (10/30/100 s), queue size (50). |
| [sim/topology.py](sim/topology.py) | `load_cogentco_graph()` — keeps US-side connected component, projects lat/lon → metres, rescales to ~5000 km box, stores projection params on the graph. `apply_projection()`/`invert_projection()` — forward/inverse map for any external dataset. `assign_resources()` — heterogeneous CPU + bandwidth + propagation delay based on degree. `cluster_nodes()` — k-means on (degree, betweenness, first-2 Laplacian eigenvectors). |
| [sim/city_map.py](sim/city_map.py) | `load_road_graph(ref_graph)` — OSMnx download (with retries) + cache + projection into ref_graph coordinates + keeps largest weakly-connected component. `get_road_sample_points()` — sample every N metres along edges for the coverage test. `get_random_node()`/`get_random_route()` — shortest-path routes with retry. |
| [sim/nodes.py](sim/nodes.py) | `check_road_coverage()` — KD-tree query, supports scalar OR per-node radii. `place_micro_fog_nodes()` — greedy placement on uncovered road samples. `nearest_node()`/`is_in_coverage()` — KD-tree backed. |
| [sim/fog_node.py](sim/fog_node.py) | `FogNode` class with dual capacity pool (`C_main = (1-δ)·Cn` general, `C_res = δ·Cn` reserved for Emergency). Two-stage admission: time feasibility AND resource availability. `admit_with_fallback()` — try primary → iterate immediate graph neighbors → hard reject. `step()` — completes finished requests, frees CPU + bandwidth, dispatches queued requests greedily. |
| [sim/vehicles.py](sim/vehicles.py) | `Vehicle` class — edge-interpolated movement on the road graph at `VEHICLE_SPEED`. Picks a new random shortest-path route when one finishes. Tracks `connected_fog_node` for handover detection. |
| [sim/requests.py](sim/requests.py) | `VNF` and `Request` tuple `(Fr, br, ar, sr, κr, Lr)`. Class convention here: `1 = Emergency, 2 = Safety, 3 = Normal`. `generate_requests()` — Bernoulli arrival, random VNF chain length and CPU demand. |
| [sim/request_types.py](sim/request_types.py) | Frozen `RequestType` dataclass + 15 named templates (EMERGENCY_SOS, COLLISION_ALERT, LANE_GUIDANCE, …) with realistic CPU/data/deadline/bandwidth values. **Defined but not currently imported anywhere.** Note: priority numbering is inverted from `requests.py` (3 = Emergency here). |
| [sim/tracker.py](sim/tracker.py) | `CoverageTracker` — per-step coverage check + handover detection (handover = nearest fog node changed). Tracks acceptance rate, deadline satisfaction, average E2E/queueing/processing delays. Writes 4 CSV logs. |
| [sim/visualize.py](sim/visualize.py) | `plot_final_state()` — geographic plot in real lat/lon on a Natural Earth basemap with Zoo disks, micro-fog disks, roads, vehicles. `run_animated()` — live `FuncAnimation` of vehicles moving on the road network. Falls back to simulation-coordinate plots if Cogentco graph or geopandas unavailable. |

### Legacy / not on the main path

These are kept for reference but aren't imported by [main.py](main.py):

- [fog_network_sim.py](fog_network_sim.py) — original single-file simulator (pre-refactor)
- [record_sim.py](record_sim.py) — early recording script
- [sim/opencellid.py](sim/opencellid.py) — OpenCellID tower loader/fog placement experiment
- [sim/plots.py](sim/plots.py) — earlier plotting helpers
- [sim_chicago.py](sim_chicago.py), [plot_chicago.py](plot_chicago.py), [plot_data_only.py](plot_data_only.py), [plot_fog_cover.py](plot_fog_cover.py), [plot_opencellid_chicago.py](plot_opencellid_chicago.py), [plot_road_levels.py](plot_road_levels.py), [plot_towers_compare.py](plot_towers_compare.py) — exploratory Chicago plot scripts

### Data files

| File | Description |
|------|-------------|
| [Cogentco.graphml](Cogentco.graphml) | Source Zoo topology — auto-downloaded if missing |
| [illinois_highways.graphml](illinois_highways.graphml) | Cached Illinois OSM motorway network |
| `chicago_roads*.graphml` | Cached Chicago OSM extracts at multiple detail levels |
| [opencellid_us.csv](opencellid_us.csv) | OpenCellID tower dump (used by legacy scripts) |
| `ne_110m_admin_1_states_provinces.*`, `ne_states.gpkg`, `illinois_boundary.gpkg` | Natural Earth / Illinois geometries for map backgrounds |
| [fog_nodes_illinois_all.npz](fog_nodes_illinois_all.npz) | Pre-computed fog node positions (legacy) |

### Output artifacts (produced by a run of `main.py`)

| File | Description |
|------|-------------|
| [simulation_summary.csv](simulation_summary.csv) | KPI summary table |
| [step_log.csv](step_log.csv) | Per-step coverage and handover counts |
| [handover_log.csv](handover_log.csv) | Every handover event (step, vehicle, from, to, distance) |
| [request_log.csv](request_log.csv) | Per-request outcome (class, deadline, accepted, delay, …) |
| [fog_network_proof.png](fog_network_proof.png) | Final geographic plot |
| [chicago_sim.gif](chicago_sim.gif), [chicago_sim_final.png](chicago_sim_final.png) | Earlier Chicago run artifacts |
