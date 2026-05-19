"""
Chicago Vehicular Fog Simulation
50 vehicles, random speeds 10-60 km/h, 20-second run.
Each vehicle connects to K_PATHS fog nodes simultaneously (k-shortest paths).
Primary = nearest in-range node.  Backups = next closest in-range nodes.
Handover recorded when the primary node changes.
"""

import numpy as np
import pandas as pd
import osmnx as ox
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import sys
sys.path.insert(0, '.')

np.random.seed(42)

# ── Parameters ────────────────────────────────────────────────────────
N_VEHICLES        = 50
SPEED_MIN_KMH     = 50.0
SPEED_MAX_KMH     = 100.0
COVERAGE_RADIUS_M = 2000.0
K_PATHS           = 3           # simultaneous fog-node connections per vehicle (3–5)
SIM_SECONDS       = 20.0
DT                = 0.5         # seconds per simulation step
FPS               = 4           # animation playback fps
ROAD_SAMPLE_M     = 150.0
GRID_STEP_M       = 400.0
N_MANUAL_MAX      = 12

SPEED_MIN_MPS = SPEED_MIN_KMH / 3.6
SPEED_MAX_MPS = SPEED_MAX_KMH / 3.6

# ── 1. Road network ───────────────────────────────────────────────────
print('Loading road network...')
G = ox.load_graphml('chicago_roads_l4.graphml')

all_lats = np.array([G.nodes[n]['y'] for n in G.nodes()])
all_lons = np.array([G.nodes[n]['x'] for n in G.nodes()])
lat_min, lat_max = all_lats.min(), all_lats.max()
lon_min, lon_max = all_lons.min(), all_lons.max()
lat_mid   = (lat_min + lat_max) / 2
m_per_lat = 111_000.0
m_per_lon = 111_000.0 * np.cos(np.radians(lat_mid))
aspect    = 1.0 / np.cos(np.radians(lat_mid))

def to_m(lat, lon):
    return np.array([(lon - lon_min) * m_per_lon, (lat - lat_min) * m_per_lat])

def to_m_arr(lats, lons):
    return np.column_stack([(lons - lon_min) * m_per_lon,
                             (lats - lat_min) * m_per_lat])

# Cache node positions
node_latlon = {n: (G.nodes[n]['y'], G.nodes[n]['x']) for n in G.nodes()}

# Neighbor lookup — undirected so no dead ends
node_neighbors = {}
for n in G.nodes():
    node_neighbors[n] = list(set(list(G.successors(n)) + list(G.predecessors(n))))

valid_nodes = np.array([n for n in G.nodes() if len(node_neighbors[n]) > 0])
print(f'  {G.number_of_nodes():,} nodes  {G.number_of_edges():,} edges  '
      f'{len(valid_nodes):,} routable nodes')

# ── 2. Build fog nodes (greedy set cover + manual gap-fill) ───────────
print('\nBuilding fog nodes...')

# Road sample points
chunks = []
for u, v in G.edges():
    la1, lo1 = node_latlon[u]
    la2, lo2 = node_latlon[v]
    length = np.hypot((lo2 - lo1) * m_per_lon, (la2 - la1) * m_per_lat)
    n_s = max(1, int(length / ROAD_SAMPLE_M))
    ts  = np.linspace(0, 1, n_s + 1)
    chunks.append(to_m_arr((1 - ts) * la1 + ts * la2,
                            (1 - ts) * lo1 + ts * lo2))
road_xy = np.vstack(chunks)
print(f'  Road sample points: {len(road_xy):,}')

# OpenCelliD candidates
cols = ['radio','mcc','net','area','cell','unit',
        'lon','lat','range','samples','changeable','created','updated','averageSignal']
df   = pd.read_csv('opencellid_us.csv', header=None, names=cols,
                   usecols=['radio','lat','lon'])
ocid = df[(df['radio'] == 'LTE') &
          (df['lat'] >= lat_min) & (df['lat'] <= lat_max) &
          (df['lon'] >= lon_min) & (df['lon'] <= lon_max)].copy()
ocid['lat_r'] = (ocid['lat'] * 1000).round() / 1000
ocid['lon_r'] = (ocid['lon'] * 1000).round() / 1000
ocid = ocid.drop_duplicates(subset=['lat_r', 'lon_r'])
tower_lats = ocid['lat_r'].values
tower_lons = ocid['lon_r'].values
tower_xy   = to_m_arr(tower_lats, tower_lons)

road_tree  = cKDTree(road_xy)
cov_arrays = road_tree.query_ball_point(tower_xy, r=COVERAGE_RADIUS_M)

rows, cols_idx = [], []
for i, arr in enumerate(cov_arrays):
    rows.extend([i] * len(arr))
    cols_idx.extend(arr)
M = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols_idx)),
               shape=(len(tower_xy), len(road_xy)))

uncov    = np.ones(len(road_xy), dtype=np.float32)
selected = []
while True:
    counts = M.dot(uncov)
    best_i = int(counts.argmax())
    if counts[best_i] == 0:
        break
    selected.append(best_i)
    uncov[cov_arrays[best_i]] = 0.0
    if not uncov.any():
        break

sel_lats = tower_lats[selected]
sel_lons = tower_lons[selected]
print(f'  OpenCelliD fog nodes: {len(selected)}')

# Manual gap-fill
xc = np.arange(0, (lon_max - lon_min) * m_per_lon + GRID_STEP_M, GRID_STEP_M)
yc = np.arange(0, (lat_max - lat_min) * m_per_lat + GRID_STEP_M, GRID_STEP_M)
gx, gy   = np.meshgrid(xc, yc)
grid_xy  = np.column_stack([gx.ravel(), gy.ravel()])
grid_cov = road_tree.query_ball_point(grid_xy, r=COVERAGE_RADIUS_M)

manual_xy_list = []
uncov_m = uncov.copy()
for _ in range(N_MANUAL_MAX):
    counts = np.array([uncov_m[arr].sum() if arr else 0 for arr in grid_cov])
    best_i = int(counts.argmax())
    if counts[best_i] < 50:
        break
    manual_xy_list.append(grid_xy[best_i])
    uncov_m[grid_cov[best_i]] = 0.0

manual_xy   = np.array(manual_xy_list)
manual_lats = manual_xy[:, 1] / m_per_lat + lat_min
manual_lons = manual_xy[:, 0] / m_per_lon + lon_min
print(f'  Manual gap-fill nodes: {len(manual_lats)}')

# Combined fog layer
fog_lats    = np.concatenate([sel_lats, manual_lats])
fog_lons    = np.concatenate([sel_lons, manual_lons])
fog_xy      = to_m_arr(fog_lats, fog_lons)
fog_tree    = cKDTree(fog_xy)
n_ocid_fog  = len(sel_lats)
print(f'  Total fog nodes: {len(fog_lats)}')

# ── 3. Vehicle class ──────────────────────────────────────────────────
class Vehicle:
    __slots__ = ['node_a', 'node_b', 'progress', 'speed',
                 'lat', 'lon', 'fog_idx', 'backup_idxs', 'n_active', 'covered']

    def __init__(self):
        self.node_a      = np.random.choice(valid_nodes)
        nb               = node_neighbors[self.node_a]
        self.node_b      = np.random.choice(nb)
        self.progress    = np.random.random()
        self.speed       = np.random.uniform(SPEED_MIN_MPS, SPEED_MAX_MPS)
        la, lo           = node_latlon[self.node_a]
        self.lat, self.lon = la, lo
        self.fog_idx     = -1       # primary fog node index (-1 = none)
        self.backup_idxs = []       # indices of backup fog nodes
        self.n_active    = 0        # total in-range connections
        self.covered     = False

    def step(self, dt):
        la1, lo1 = node_latlon[self.node_a]
        la2, lo2 = node_latlon[self.node_b]
        length = max(1.0, np.hypot((lo2 - lo1) * m_per_lon,
                                    (la2 - la1) * m_per_lat))
        self.progress += self.speed * dt / length
        while self.progress >= 1.0:
            self.progress -= 1.0
            self.node_a = self.node_b
            nb = node_neighbors[self.node_a]
            self.node_b = np.random.choice(nb) if nb else self.node_a
        t = self.progress
        la1, lo1 = node_latlon[self.node_a]
        la2, lo2 = node_latlon[self.node_b]
        self.lat = (1 - t) * la1 + t * la2
        self.lon = (1 - t) * lo1 + t * lo2

    def update_connection(self):
        """Query k nearest fog nodes; all within COVERAGE_RADIUS_M become active connections."""
        xy = to_m(self.lat, self.lon)
        k  = min(K_PATHS, len(fog_lats))
        dists, idxs = fog_tree.query(xy, k=k)
        # Ensure arrays even when k=1
        if k == 1:
            dists, idxs = np.array([dists]), np.array([idxs])
        in_range = dists <= COVERAGE_RADIUS_M
        active   = idxs[in_range]
        if len(active) > 0:
            self.fog_idx     = int(active[0])          # primary = nearest
            self.backup_idxs = [int(i) for i in active[1:]]
            self.n_active    = len(active)
            self.covered     = True
        else:
            self.fog_idx     = -1
            self.backup_idxs = []
            self.n_active    = 0
            self.covered     = False

# ── 4. Simulation loop ────────────────────────────────────────────────
print(f'\nInitializing {N_VEHICLES} vehicles...')
vehicles = [Vehicle() for _ in range(N_VEHICLES)]
for v in vehicles:
    v.update_connection()

n_steps         = int(SIM_SECONDS / DT)
cov_pct_log     = []
avg_conn_log    = []               # avg active connections per step
primary_ho      = np.zeros(N_VEHICLES, dtype=int)   # primary handovers per vehicle
soft_ho         = np.zeros(N_VEHICLES, dtype=int)   # backup-set changes per vehicle
prev_primary    = np.array([v.fog_idx     for v in vehicles])
prev_backups    = [set(v.backup_idxs)     for v in vehicles]
frames          = []               # (lats, lons, primary_fogs, backup_fogs, covered, n_active)

print(f'Running {SIM_SECONDS}s simulation ({n_steps} steps, K_PATHS={K_PATHS})...')
for step in range(n_steps):
    for v in vehicles:
        v.step(DT)
        v.update_connection()

    lats     = np.array([v.lat      for v in vehicles])
    lons     = np.array([v.lon      for v in vehicles])
    fogs     = np.array([v.fog_idx  for v in vehicles])
    backups  = [v.backup_idxs       for v in vehicles]
    covered  = np.array([v.covered  for v in vehicles])
    n_active = np.array([v.n_active for v in vehicles])

    # Primary handover: primary node changed while vehicle is covered
    p_changed = (fogs != prev_primary) & covered
    primary_ho += p_changed.astype(int)

    # Soft handover: backup set changed (but primary may be same)
    for i, v in enumerate(vehicles):
        if set(backups[i]) != prev_backups[i]:
            soft_ho[i] += 1

    prev_primary = fogs.copy()
    prev_backups = [set(b) for b in backups]

    pct      = covered.mean() * 100
    avg_conn = n_active.mean()
    cov_pct_log.append(pct)
    avg_conn_log.append(avg_conn)
    frames.append((lats.copy(), lons.copy(), fogs.copy(),
                   [list(b) for b in backups], covered.copy(), n_active.copy()))

    t = (step + 1) * DT
    if (step + 1) % 8 == 0:
        print(f'  t={t:5.1f}s  coverage={pct:.0f}%  '
              f'avg_connections={avg_conn:.1f}  '
              f'primary_handovers={primary_ho.sum()}')

print(f'\nSimulation summary:')
print(f'  K_PATHS (max connections)  : {K_PATHS}')
print(f'  Avg connections/vehicle    : {np.mean(avg_conn_log):.2f}')
print(f'  Min connections/vehicle    : {np.min(avg_conn_log):.2f}')
print(f'  Avg vehicle coverage       : {np.mean(cov_pct_log):.1f}%')
print(f'  Min vehicle coverage       : {np.min(cov_pct_log):.1f}%')
print(f'  Primary handovers (total)  : {primary_ho.sum()}')
print(f'  Primary handovers/vehicle  : {primary_ho.mean():.1f}')
print(f'  Soft handovers (total)     : {soft_ho.sum()}')
print(f'  Soft handovers/vehicle     : {soft_ho.mean():.1f}')

# ── 5. Road edge buckets (for drawing) ───────────────────────────────
print('\nBuilding road draw data...')
road_styles = {
    'motorway':    ('#c0392b', 1.6),
    'trunk':       ('#e67e22', 1.1),
    'primary':     ('#444444', 0.6),
    'secondary':   ('#666666', 0.45),
    'tertiary':    ('#999999', 0.30),
    'residential': ('#cccccc', 0.20),
}
buckets = {t: ([], []) for t in road_styles}
for u, v, data in G.edges(data=True):
    hw = data.get('highway', '')
    if isinstance(hw, list):
        hw = hw[0]
    base = hw.replace('_link', '')
    if base not in buckets:
        base = 'residential'
    lo1, la1 = node_latlon[u][1], node_latlon[u][0]
    lo2, la2 = node_latlon[v][1], node_latlon[v][0]
    buckets[base][0].extend([lo1, lo2, None])
    buckets[base][1].extend([la1, la2, None])

# ── 6. Animation ──────────────────────────────────────────────────────
print('Building animation...')
fig, ax = plt.subplots(figsize=(11, 13), facecolor='white')
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

ax.add_patch(patches.Rectangle(
    (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
    facecolor='#f7f7f7', linewidth=0, zorder=0))

draw_order = ['residential', 'tertiary', 'secondary', 'primary', 'trunk', 'motorway']
for t in draw_order:
    if not buckets[t][0]:
        continue
    color, lw = road_styles[t]
    ax.plot(buckets[t][0], buckets[t][1], '-',
            color=color, linewidth=lw, alpha=0.65, zorder=1,
            solid_capstyle='round')

# Fog nodes (static)
ax.scatter(sel_lons, sel_lats,
           s=10, c='#1565c0', marker='o', alpha=0.7, zorder=5, edgecolors='none')
ax.scatter(manual_lons, manual_lats,
           s=28, c='#cc0000', marker='D', alpha=0.85, zorder=5, edgecolors='none')

# Dynamic: backup connection lines (thin, orange)
backup_lc = LineCollection([], colors='#ff8c00', linewidths=0.7,
                           alpha=0.6, linestyle='dashed', zorder=6)
ax.add_collection(backup_lc)

# Dynamic: primary connection lines (solid, blue, thicker)
primary_lc = LineCollection([], colors='#2196F3', linewidths=1.2,
                            alpha=0.75, zorder=7)
ax.add_collection(primary_lc)

# Dynamic: vehicles  (green=connected, red=not)
lats0, lons0, fogs0, backs0, cov0, nact0 = frames[0]
colors0 = ['#00cc44' if c else '#ff2200' for c in cov0]
veh_sc = ax.scatter(lons0, lats0, s=28, c=colors0,
                    marker='o', zorder=8, edgecolors='white', linewidths=0.4)

# Time / stats label
info_box = ax.text(
    lon_min + 0.005, lat_max - 0.005,
    't = 0.0 s',
    fontsize=10, fontweight='bold', color='black',
    va='top', ha='left', zorder=15,
    bbox=dict(boxstyle='round,pad=0.35', facecolor='white', alpha=0.88, edgecolor='#aaa'))

# Axes style
ax.set_xlim(lon_min, lon_max)
ax.set_ylim(lat_min, lat_max)
ax.set_aspect(aspect)
ax.set_xlabel('Longitude', fontsize=10)
ax.set_ylabel('Latitude',  fontsize=10)
ax.grid(True, linestyle=':', alpha=0.25, color='#aaaaaa', zorder=0)
for sp in ax.spines.values():
    sp.set_edgecolor('#999')

ax.set_title(
    f'Chicago Vehicular Fog Simulation  —  {N_VEHICLES} vehicles  |  '
    f'k-shortest paths (K={K_PATHS})\n'
    f'{len(fog_lats)} fog nodes ({n_ocid_fog} OpenCelliD + {len(manual_lats)} manual)  |  '
    f'r = {COVERAGE_RADIUS_M/1000:.1f} km  |  '
    f'speed {SPEED_MIN_KMH:.0f}–{SPEED_MAX_KMH:.0f} km/h',
    fontsize=10, fontweight='bold', pad=10)

leg = [
    mlines.Line2D([], [], marker='o', color='w', markerfacecolor='#1565c0',
                  markersize=6, label=f'OpenCelliD fog node ({n_ocid_fog})'),
    mlines.Line2D([], [], marker='D', color='w', markerfacecolor='#cc0000',
                  markersize=7, label=f'Manual gap node ({len(manual_lats)})'),
    mlines.Line2D([], [], marker='o', color='w', markerfacecolor='#00cc44',
                  markersize=7, label='Vehicle (connected)'),
    mlines.Line2D([], [], marker='o', color='w', markerfacecolor='#ff2200',
                  markersize=7, label='Vehicle (no coverage)'),
    mlines.Line2D([], [], color='#2196F3', lw=1.5, label='Primary connection'),
    mlines.Line2D([], [], color='#ff8c00', lw=0.8, linestyle='dashed',
                  label='Backup connection'),
]
ax.legend(handles=leg, loc='lower right', fontsize=8.5,
          framealpha=0.92, facecolor='white')

def update(frame_idx):
    lats, lons, fogs, backups, covered, n_active = frames[frame_idx]
    t = (frame_idx + 1) * DT

    # Vehicle positions + colors
    veh_sc.set_offsets(np.column_stack([lons, lats]))
    veh_sc.set_facecolor(['#00cc44' if c else '#ff2200' for c in covered])

    # Primary connection lines (solid blue)
    pri_segs = []
    for i in range(N_VEHICLES):
        if covered[i] and fogs[i] >= 0:
            pri_segs.append([[lons[i], lats[i]],
                             [fog_lons[fogs[i]], fog_lats[fogs[i]]]])
    primary_lc.set_segments(pri_segs)

    # Backup connection lines (dashed grey)
    bk_segs = []
    for i in range(N_VEHICLES):
        for bidx in backups[i]:
            bk_segs.append([[lons[i], lats[i]],
                            [fog_lons[bidx], fog_lats[bidx]]])
    backup_lc.set_segments(bk_segs)

    pct      = covered.mean() * 100
    avg_conn = n_active.mean()
    info_box.set_text(
        f't = {t:.1f} s  |  connected: {int(covered.sum())}/{N_VEHICLES} ({pct:.0f}%)  '
        f'|  avg links/vehicle: {avg_conn:.1f}')

    return veh_sc, primary_lc, backup_lc, info_box

print(f'Rendering {len(frames)} frames at {FPS} fps...')
ani = FuncAnimation(fig, update, frames=len(frames),
                    interval=1000 // FPS, blit=True)
ani.save('chicago_sim.gif', writer=PillowWriter(fps=FPS))
print('Saved: chicago_sim.gif')

# ── 7. Final-state static image ───────────────────────────────────────
print('Saving final-state image...')
update(len(frames) - 1)
plt.savefig('chicago_sim_final.png', dpi=160, bbox_inches='tight', facecolor='white')
print('Saved: chicago_sim_final.png')
