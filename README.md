# Chicago Vehicular Fog Computing Simulation

A Python simulator for **vehicular computation offloading** in the Chicago
metropolitan area. 50 vehicles drive on the real OpenStreetMap road network
and each maintains up to 3 simultaneous connections to fog nodes placed at
real OpenCelliD LTE tower locations. Coverage and handovers are tracked
across a 20-second simulation and the output is saved as an MP4 + CSV logs.

For a deep dive into what the simulation models, see [SIMULATION.md](SIMULATION.md).

---

## How to run

### 1. Get a Python environment

You need Python 3.11+ installed on your machine.

```powershell
# Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

This pulls in six packages: numpy, pandas, scipy, matplotlib, osmnx, and
imageio-ffmpeg (which bundles its own ffmpeg.exe so no system install is needed).

### 3. Run the simulation

```powershell
python sim_chicago.py
```

That's the whole command. Takes ~60 seconds to complete on a modern laptop.

---

## What each run produces

Every invocation creates a **fresh timestamped folder** at
`runs/<YYYY-MM-DD_HH-MM-SS>/` containing five files:

| File | Size | Contents |
|---|---|---|
| `chicago_sim.mp4`       | ~1 MB  | 20-second animation of vehicles + fog network |
| `chicago_sim_final.png` | ~2 MB  | High-resolution snapshot of the final frame |
| `step_log.csv`          | ~8 KB  | Per-step: time, coverage %, avg connections, handover counts |
| `handover_log.csv`      | ~1 KB  | One row per individual primary handover event |
| `summary.csv`           | ~1 KB  | Run parameters + final aggregate metrics |

Previous runs are never overwritten — you can run the simulation many times
and compare runs side by side.

The script also prints progress and the final summary to the console.

---

## Tweaking the simulation

Every parameter is at the top of [sim_chicago.py](sim_chicago.py):

```python
N_VEHICLES        = 50          # number of vehicles
SPEED_MIN_KMH     = 50.0        # min vehicle speed
SPEED_MAX_KMH     = 100.0       # max vehicle speed
COVERAGE_RADIUS_M = 2000.0      # fog-node coverage radius (metres)
K_PATHS           = 3           # max simultaneous fog connections per vehicle
SIM_SECONDS       = 20.0        # total simulated time
DT                = 0.0667      # simulation timestep
FPS               = 15          # video playback fps
ROAD_SAMPLE_M     = 150.0       # spacing of road sample points (set cover)
GRID_STEP_M       = 400.0       # grid resolution for manual gap-fill
N_MANUAL_MAX      = 12          # cap on manual gap-fill node count
```

Change any of them and re-run. Each parameter is explained in detail in
[SIMULATION.md §9](SIMULATION.md#9-all-parameters-explained).

---

## Files in this repo

```
.
├── sim_chicago.py             # The simulator (edit + run this)
├── chicago_roads_l4.graphml   # 71 MB — Chicago OSM road network
├── opencellid_us.csv          # 40 MB — OpenCelliD LTE tower database
├── requirements.txt           # Pinned Python dependencies
├── README.md                  # This file (how to run)
├── SIMULATION.md              # What the simulation does + all parameters
└── runs/                      # Created on first run; gitignored
    └── <timestamp>/
        ├── chicago_sim.mp4
        ├── chicago_sim_final.png
        ├── step_log.csv
        ├── handover_log.csv
        └── summary.csv
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError` | venv not activated | Re-run `Activate.ps1` then `pip install -r requirements.txt` |
| `FileNotFoundError: chicago_roads_l4.graphml` | running from wrong folder | `cd` into the project directory before running |
| Console shows `UnicodeEncodeError` | Windows cp1252 codec | Prefix with `$env:PYTHONIOENCODING="utf-8";` (PowerShell) |
| MP4 won't open | rare codec issue | The file is libx264 yuv420p — try VLC or open it in a browser |

---

## Data sources

- **Road network** — OpenStreetMap, exported with OSMnx
- **LTE towers** — [OpenCelliD](https://opencellid.org/) (CC BY-SA 4.0)

Both files are committed to the repo so the simulation has zero network
dependencies at runtime.
