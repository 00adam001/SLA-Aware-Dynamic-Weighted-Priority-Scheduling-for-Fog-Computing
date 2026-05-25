# Chicago Vehicular Fog Computing Simulation

A Python simulator for vehicular computation offloading in the Chicago metro
area. 50 vehicles drive on the real OpenStreetMap road network. Fog nodes are
selected from real OpenCelliD LTE tower locations via greedy minimum set-cover,
plus a small number of manually placed gap-fill nodes. Each vehicle maintains
up to K = 3 simultaneous fog-node connections (primary + backups) within a 2 km
radius. Primary and soft handovers are tracked across the run.

---

## Quick start

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the simulation
python sim_chicago.py
```

That's it. The script is self-contained — no other modules need to be present.

---

## What each run produces

Every invocation creates a fresh timestamped folder at `runs/<YYYY-MM-DD_HH-MM-SS>/`
with five files:

| File | Contents |
|---|---|
| `chicago_sim.mp4`       | 20-second animation: vehicles, fog nodes, coverage disks, primary + backup connection lines |
| `chicago_sim_final.png` | Static snapshot of the final frame |
| `step_log.csv`          | Per-step row: time, coverage %, avg connections per vehicle, primary & soft handover counts |
| `handover_log.csv`      | One row per individual primary handover event (step, time, vehicle, from-fog, to-fog) |
| `summary.csv`           | Run parameters + final aggregates |

Console output mirrors `summary.csv` plus per-step progress every ~0.5 s of simulated time.

---

## Data files included

| File | Description |
|---|---|
| `chicago_roads_l4.graphml` | Chicago full urban OSM road network (motorway + trunk + primary + secondary + tertiary + residential). 51,878 nodes / 140,877 edges. Pre-exported via OSMnx so no download is needed. |
| `opencellid_us.csv`        | Raw OpenCelliD US LTE tower database. Filtered to the Chicago bounding box at runtime. Source: <https://opencellid.org/> |

Both files are required for the simulation to run. The script doesn't download
anything; it reads these files from the project directory.

---

## Tunable parameters

All knobs live at the top of [sim_chicago.py](sim_chicago.py):

```python
N_VEHICLES        = 50          # number of vehicles
SPEED_MIN_KMH     = 50.0        # min vehicle speed
SPEED_MAX_KMH     = 100.0       # max vehicle speed
COVERAGE_RADIUS_M = 2000.0      # fog-node coverage radius (metres)
K_PATHS           = 3           # max simultaneous fog connections per vehicle
SIM_SECONDS       = 20.0        # total simulated time
DT                = 0.0667      # simulation timestep (smaller = smoother motion)
FPS               = 15          # video playback fps
ROAD_SAMPLE_M     = 150.0       # spacing of road sample points (set cover)
GRID_STEP_M       = 400.0       # grid resolution for manual gap-fill candidates
N_MANUAL_MAX      = 12          # cap on manual gap-fill node count
```

Edit, save, re-run — a new timestamped folder is created each time so old runs
are never overwritten.

---

## Simulating a different region

The Chicago bounding box (lat 41.64–42.02, lon −87.94 to −87.52) is implicit in
the road graphml. To simulate elsewhere:

1. Export a new road graph with OSMnx (`ox.graph_from_bbox(...)` then
   `ox.save_graphml(G, 'mycity_roads.graphml')`).
2. Replace the `chicago_roads_l4.graphml` filename on line 44 with your file.
3. The OpenCelliD filter and projection math auto-derive their bounding box
   from the road graph extent, so no other edits are needed.

---

## How fog placement works

1. Sample every road edge at 150 m intervals → ~293,000 sample points.
2. For every OpenCelliD LTE tower in the bbox, find all road samples within
   `COVERAGE_RADIUS_M`. This builds a sparse tower-to-sample coverage matrix.
3. **Greedy minimum set cover**: repeatedly pick the tower that covers the
   most still-uncovered samples; mark its samples covered; repeat until no
   tower can cover anything new. This selects the minimum number of real
   towers that together cover every road sample reachable from any tower.
4. **Manual gap-fill**: build a 400 m grid of synthetic candidate points,
   pick up to `N_MANUAL_MAX` of them by the same greedy rule to cover any
   road samples that no tower could reach.

The result: every road sample within range of some fog node, using ~225
nodes total on a ~3,700 km road network.
