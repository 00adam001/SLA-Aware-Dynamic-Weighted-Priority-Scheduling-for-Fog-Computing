"""
Central configuration for the Vehicular Fog Computing Simulation.

Architecture (two separate layers):
  Fog layer   — Internet Topology Zoo, Cogentco backbone (~78 US nodes).
                Each Zoo node is a fog *core* node with a modeled wireless
                service radius (not provided by Zoo; this is our choice).
                Inter-fog links come directly from the Zoo graph.
  Vehicle layer — OpenStreetMap US motorway network via OSMnx.
                Vehicles follow shortest-path routes between road intersections
                and never jump between Zoo nodes directly.

References:
  Zoo topology — S. Knight et al., "The Internet Topology Zoo," IEEE JSAC, 2011.
  Road network — G. Boeing, "OSMnx," Computers, Environment and Urban Systems, 2017.
"""

# ─── Study region ─────────────────────────────────────
REGION_NAME = "illinois"
# Bounding box: (lat_min, lat_max, lon_min, lon_max)
REGION_BBOX = (36.97, 42.51, -91.51, -87.02)

# ─── Fog layer: Zoo core nodes ─────────────────────────
# Wireless service radius for each Cogentco Zoo node (modeling choice).
# Vehicles within this radius can offload computation to that fog core.
ZOO_FOG_RADIUS_KM = 150.0     # km — metropolitan-scale coverage per Zoo node

# ─── Fog layer: micro-fog access nodes ────────────────
# If Zoo disks leave road segments uncovered, place supplementary
# micro-fog access nodes on those roads.  They attach (via the Zoo
# backbone) to the nearest Zoo core node for actual computation.
MICRO_FOG_RADIUS_KM = 5.0     # km — street-level wireless coverage

# ─── Road coverage test ───────────────────────────────
# Spacing between sample points along road edges used to test whether
# the fog disk union fully covers every road segment.
ROAD_SAMPLE_SPACING = 5_000   # metres between consecutive sample points

# ─── Vehicle layer ────────────────────────────────────
NUM_VEHICLES  = 20      # vehicles on the OSM road network
VEHICLE_SPEED = 30      # m/s  (30 m/s = 108 km/h)

# ─── Simulation ───────────────────────────────────────
STEP_DURATION_S = 1.0   # 1 simulation step = 1 real second
SIM_STEPS       = 300   # total duration = 300 s (5 min of driving)
RANDOM_SEED     = 42

# ─── Visualization ────────────────────────────────────
ANIMATION_INTERVAL = 150   # ms between animation frames
ANIMATION_FRAMES   = 200
FIG_SIZE           = (16, 10)
SAVE_PLOT          = True
PLOT_FILENAME      = "fog_network_proof.png"
PLOT_DPI           = 150

# ─── Node resources (heterogeneous) ───────────────────
RESERVED_POOL_RATIO = 0.2          # δ: fraction reserved for Emergency requests
CPU_HIGH_RANGE      = (200, 300)   # CPU capacity — hub-tier (high-degree) Zoo nodes
CPU_LOW_RANGE       = (20, 35)     # CPU capacity — edge-tier Zoo nodes
PROC_RATE_HIGH      = 20.0         # µn: CPU units/s (hub)
PROC_RATE_LOW       = 5.0          # µn: CPU units/s (edge)

# ─── Link resources ───────────────────────────────────
BW_HIGH_MBPS      = (10_000, 20_000)  # bandwidth on high-capacity Zoo links (Mb/s)
BW_LOW_MBPS       = (5_000, 10_000)   # bandwidth on normal Zoo links (Mb/s)
PROPAGATION_SPEED = 2e8               # m/s  (fibre ≈ 2/3 speed of light)

# ─── Request model (VNF chains) ───────────────────────
REQUEST_RATE        = 0.9
REQUEST_CLASS_PROBS = (0.1, 0.3, 0.6)   # P(Emergency=1, Safety=2, Normal=3)
VNF_CHAIN_MIN       = 2
VNF_CHAIN_MAX       = 5
VNF_CPU_RANGE       = (15, 40)
INPUT_DATA_RANGE    = (80, 100)
BW_DEMAND_RANGE     = (100, 500)

# ─── Deadlines (seconds) ──────────────────────────────
DEADLINE_EMERGENCY = 10    # collision avoidance
DEADLINE_SAFETY    = 30    # intersection control, sensor fusion
DEADLINE_NORMAL    = 100   # map updates, infotainment

# ─── Queue ────────────────────────────────────────────
QUEUE_MAX = 50

# ─── Visualization clustering ─────────────────────────
NUM_CLUSTERS = 6   # k-means zones for coloring nodes in plots
