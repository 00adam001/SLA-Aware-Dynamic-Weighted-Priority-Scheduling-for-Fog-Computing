# Simulation Design and Parameters

This document explains what `sim_chicago.py` is modelling, how each phase
works, and what every tunable parameter controls.

---

## 1. Research context

The simulation models a **Vehicular Fog Computing** network: vehicles moving
through a city offload latency-sensitive computation (perception, navigation,
infotainment, V2X safety messages) to nearby roadside fog nodes instead of a
distant cloud. The research question is **what fraction of urban roads can
be covered by real-world LTE infrastructure**, and how robust each vehicle's
connection is when it can talk to multiple fog nodes simultaneously
(K-shortest-paths multipath connectivity).

---

## 2. Study area

| Property | Value |
|---|---|
| Region | Chicago metropolitan area |
| Bounding box (derived from road graph) | lat 41.64–42.02, lon −87.94 to −87.52 |
| Approx. dimensions | ~35 km wide × ~42 km tall |
| Coordinate system | Equirectangular projection centred on the bbox mid-latitude, with `m_per_lat = 111 000` and `m_per_lon = 111 000 · cos(lat_mid)` |

---

## 3. Data sources

### Road network — [chicago_roads_l4.graphml](chicago_roads_l4.graphml)
- Source: OpenStreetMap, downloaded via OSMnx with the filter
  `["highway"~"motorway|trunk|primary|secondary|tertiary|residential"]`
- 51,878 nodes, 140,877 directed edges
- Every node has `(x=lon, y=lat)` in WGS84 degrees
- Every edge carries a `highway` tag used only for plot styling
- Pre-exported so the simulator does not need a live OSMnx download

### LTE tower locations — [opencellid_us.csv](opencellid_us.csv)
- Source: OpenCelliD (<https://opencellid.org/>), CC BY-SA 4.0
- ~41 MB raw US dump; the simulator filters at load time to:
  - `radio == 'LTE'`
  - Inside the Chicago bbox
  - Deduplicated to ~100 m grid (multiple OpenCelliD records often share a
    physical mast)
- ~3,600 unique LTE sites in the bbox after filtering

---

## 4. Fog node placement (one-shot, at start of every run)

The script picks fog node locations using a two-stage process:

### Stage 1 — Greedy minimum set cover over real LTE towers

1. **Sample road points**: every road edge is divided into segments of
   `ROAD_SAMPLE_M = 150 m`. With ~2,000 km of road in the bbox this gives
   ~293,000 sample points.
2. **Build sparse coverage matrix**: for each candidate LTE tower, find every
   road sample within `COVERAGE_RADIUS_M = 2,000 m` (cKDTree ball query). The
   tower → sample mapping is stored as a `scipy.sparse.csr_matrix` of shape
   `(n_towers, n_samples)`.
3. **Greedy cover loop**: pick the tower that covers the most still-uncovered
   road samples; mark those covered; repeat until no tower can cover anything
   new. This selects the **minimum-size subset** of real LTE towers that
   together cover every road sample reachable from any tower.

   Typical result: ~213 towers selected from ~3,600 candidates.

### Stage 2 — Manual gap-fill on synthetic grid

Some road samples lie outside every LTE tower's `COVERAGE_RADIUS_M` (rare
gaps, e.g. in industrial or undeveloped areas). To cover these:

1. Build a uniform grid of candidate points at `GRID_STEP_M = 400 m` spacing
   across the bbox.
2. Apply the same greedy set-cover, but on the remaining uncovered samples,
   capped at `N_MANUAL_MAX = 12` new nodes.
3. A grid candidate is only adopted if it covers at least 50 still-uncovered
   road samples (avoids adding nodes that barely help).

   Typical result: ~12 manual nodes.

**Total fog network**: ~225 nodes covering virtually every road sample.

---

## 5. Vehicle mobility layer

Each of the `N_VEHICLES = 50` vehicles is represented by a `Vehicle` object:

- Spawned at a random valid road node
- Heading: picks a random neighbour as `node_b`
- Speed: drawn once at spawn time from
  `Uniform(SPEED_MIN_KMH, SPEED_MAX_KMH)` and held constant
- Position: linearly interpolated between `node_a` and `node_b` using
  `progress ∈ [0, 1]`
- When `progress >= 1.0`, the vehicle arrives at `node_b`, that becomes the
  new `node_a`, and a random neighbour becomes the new `node_b`. This
  produces continuous **random-walk movement on the real road graph**.

Vehicles never leave the road network and never magically teleport — every
position is a real `(lat, lon)` pair on a real OSM road segment.

---

## 6. Connection model: K-paths multipath

At every simulation step, each vehicle re-queries the fog graph:

1. Build a `cKDTree` over the 225 fog node positions (done once, cached).
2. For the vehicle's current position, find the `K_PATHS = 3` nearest fog
   nodes.
3. Of those 3, keep only the ones within `COVERAGE_RADIUS_M`.
4. The **primary** connection is the nearest in-range node.
5. The **backups** are the remaining in-range nodes (up to 2).

This models **simultaneous redundant connectivity**: a vehicle isn't
single-homed to one fog node — it maintains parallel channels to multiple
fog nodes for fault tolerance and load balancing.

`v.covered = True` if at least one node is in range; `v.n_active` counts how
many nodes are simultaneously connected.

---

## 7. Handover model

Two distinct handover types are tracked per vehicle per step:

| Type | Condition | Meaning |
|---|---|---|
| **Primary handover** | `fog_idx != prev_primary` AND `covered` | The nearest fog node changed while the vehicle is still in coverage — a true "service-level" handover |
| **Soft handover** | `set(backup_idxs) != prev_backups` | The backup set changed (the vehicle is now seeing different secondary fog nodes), but the primary may still be the same — a "redundancy reshuffle" |

Primary handovers are recorded as individual events
(`step, vehicle, from_fog, to_fog`) in `handover_log.csv`. Soft handover
totals are aggregated per step in `step_log.csv` and per vehicle in the
final summary.

---

## 8. The simulation loop

```
for step in range(n_steps):                 # n_steps = SIM_SECONDS / DT
    for each vehicle:
        vehicle.step(DT)                    # advance progress along road edge
        vehicle.update_connection()         # query K nearest fog nodes

    record per-step stats (coverage %, avg connections, handover counts)
    detect primary handovers (nearest changed) and soft handovers (set changed)
    snapshot positions + connections for animation frame
```

After the loop, the script:
1. Writes `step_log.csv`, `handover_log.csv`, `summary.csv`
2. Renders the 299 frames to `chicago_sim.mp4` via ffmpeg (libx264, CRF=23)
3. Saves the final frame as `chicago_sim_final.png`

---

## 9. All parameters explained

All knobs live at the top of [sim_chicago.py](sim_chicago.py).

### Vehicle parameters

| Parameter | Default | Units | Effect |
|---|---|---|---|
| `N_VEHICLES`     | 50    | count | Number of vehicles spawned. More vehicles = more handover events but no effect on fog placement. |
| `SPEED_MIN_KMH`  | 50.0  | km/h  | Lower bound for random speed at spawn. |
| `SPEED_MAX_KMH`  | 100.0 | km/h  | Upper bound. Higher speeds mean more frequent edge crossings and more handovers. |

### Fog network parameters

| Parameter | Default | Units | Effect |
|---|---|---|---|
| `COVERAGE_RADIUS_M` | 2000.0 | metres | Service radius of every fog node. Smaller → more nodes needed, more handovers, lower per-cell load. |
| `K_PATHS`           | 3      | count  | Max simultaneous connections per vehicle. K=1 = single-homed; K=3 = primary + 2 backups. |

### Time parameters

| Parameter | Default | Units | Effect |
|---|---|---|---|
| `SIM_SECONDS` | 20.0   | seconds | Total simulated time. |
| `DT`          | 0.0667 | seconds | Per-step time. Smaller = smoother motion, more frames, larger MP4. |
| `FPS`         | 15     | frames/s | Video playback frame rate. Set `FPS ≈ 1/DT` for real-time playback. |

### Coverage analysis parameters

| Parameter | Default | Units | Effect |
|---|---|---|---|
| `ROAD_SAMPLE_M` | 150.0 | metres | Spacing between road sample points used for the set-cover. Smaller = more accurate coverage check, slower. |
| `GRID_STEP_M`   | 400.0 | metres | Grid resolution for manual gap-fill candidates. |
| `N_MANUAL_MAX`  | 12    | count  | Cap on manual gap-fill nodes. Set to 0 to disable manual placement entirely. |

---

## 10. Output file formats

### `summary.csv`
Key/value table with run parameters and aggregate metrics. Useful for
comparing two runs at a glance.

### `step_log.csv`
One row per simulation step:

| Column | Description |
|---|---|
| `step`                   | Step index (0-based) |
| `time_s`                 | Simulated time at this step |
| `coverage_pct`           | % of vehicles covered at this step |
| `avg_connections`        | Average `n_active` per vehicle |
| `primary_handovers_step` | Count of primary handovers in this step |
| `soft_handovers_step`    | Count of soft handovers in this step |

### `handover_log.csv`
One row per individual primary handover event:

| Column | Description |
|---|---|
| `step`       | Step index |
| `time_s`     | Simulated time |
| `vehicle_id` | Which vehicle (0-indexed) |
| `from_fog`   | Index of previous primary fog node |
| `to_fog`     | Index of new primary fog node |

### `chicago_sim.mp4`
- 299 frames at 15 fps → ~20 s real-time playback
- libx264 codec, CRF=23, yuv420p pixel format (plays in any video app)
- ~1 MB typical file size
- Shows: roads (colour-coded by class), fog nodes (blue circles +
  red diamonds), 2 km coverage disks (orange), primary connections
  (solid blue lines), backup connections (dashed orange lines), vehicles
  (green = covered, red = out of range), and a live stats box

### `chicago_sim_final.png`
The last frame of the MP4 saved as a high-resolution PNG (DPI=160).
Useful for paper figures.

---

## 11. Random seed and reproducibility

The script uses `np.random.seed(42)` at startup. All randomness — vehicle
spawn positions, initial neighbours, and speeds — derives from this seed,
so the same code on the same datasets produces the same simulation
trajectory every time.

To get a different random run, change the seed at the top of the script.

---

## 12. Performance notes

A typical run on a modern laptop:

| Phase | Wall time |
|---|---|
| Loading road graph (.graphml parse) | ~5 s |
| Sampling road points (293K samples) | ~3 s |
| Loading + filtering OpenCelliD | ~10 s |
| Greedy set cover | ~5 s |
| Simulation loop (50 vehicles × 299 steps) | ~10 s |
| Animation rendering (ffmpeg, 299 frames) | ~30 s |
| **Total**                              | **~60 s** |
