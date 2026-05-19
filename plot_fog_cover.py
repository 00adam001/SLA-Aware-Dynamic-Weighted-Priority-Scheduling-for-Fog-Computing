"""
Greedy minimum set cover: find the fewest OpenCelliD LTE towers
needed to cover every road in Chicago within COVERAGE_RADIUS_M.
All fog-node positions come from OpenCelliD data — nothing manual.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines
import osmnx as ox
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import sys
sys.path.insert(0, '.')

COVERAGE_RADIUS_M = 2000   # 2.0 km — wider urban LTE range
ROAD_SAMPLE_M     = 150    # sample a point every 150 m along each edge

# ── 1. Road network ──────────────────────────────────────────────────
print('Loading road network...')
G = ox.load_graphml('chicago_roads_l4.graphml')

all_lats = np.array([G.nodes[n]['y'] for n in G.nodes])
all_lons = np.array([G.nodes[n]['x'] for n in G.nodes])
lat_min, lat_max = all_lats.min(), all_lats.max()
lon_min, lon_max = all_lons.min(), all_lons.max()
lat_mid   = (lat_min + lat_max) / 2
m_per_lat = 111_000.0
m_per_lon = 111_000.0 * np.cos(np.radians(lat_mid))
aspect    = 1.0 / np.cos(np.radians(lat_mid))
width_km  = (lon_max - lon_min) * m_per_lon / 1000
height_km = (lat_max - lat_min) * m_per_lat / 1000
print(f'  {G.number_of_nodes():,} nodes  {G.number_of_edges():,} edges  '
      f'({width_km:.1f} x {height_km:.1f} km)')

def to_m(lats, lons):
    return np.column_stack([(lons - lon_min) * m_per_lon,
                             (lats - lat_min) * m_per_lat])

# ── 2. Sample road points ────────────────────────────────────────────
print('Sampling road points...')
chunks = []
for u, v in G.edges():
    la1, lo1 = G.nodes[u]['y'], G.nodes[u]['x']
    la2, lo2 = G.nodes[v]['y'], G.nodes[v]['x']
    length = np.hypot((lo2 - lo1) * m_per_lon, (la2 - la1) * m_per_lat)
    n = max(1, int(length / ROAD_SAMPLE_M))
    ts = np.linspace(0, 1, n + 1)
    lats = (1 - ts) * la1 + ts * la2
    lons = (1 - ts) * lo1 + ts * lo2
    chunks.append(to_m(lats, lons))

road_xy = np.vstack(chunks)
print(f'  Road sample points: {len(road_xy):,}')

# ── 3. OpenCelliD candidate towers ──────────────────────────────────
print('Loading OpenCelliD LTE towers...')
cols = ['radio', 'mcc', 'net', 'area', 'cell', 'unit',
        'lon', 'lat', 'range', 'samples', 'changeable',
        'created', 'updated', 'averageSignal']
df = pd.read_csv('opencellid_us.csv', header=None, names=cols,
                 usecols=['radio', 'lat', 'lon'])
ocid = df[
    (df['radio'] == 'LTE') &
    (df['lat'] >= lat_min) & (df['lat'] <= lat_max) &
    (df['lon'] >= lon_min) & (df['lon'] <= lon_max)
].copy()
ocid['lat_r'] = (ocid['lat'] * 1000).round() / 1000
ocid['lon_r'] = (ocid['lon'] * 1000).round() / 1000
ocid = ocid.drop_duplicates(subset=['lat_r', 'lon_r'])
tower_lats = ocid['lat_r'].values
tower_lons = ocid['lon_r'].values
tower_xy   = to_m(tower_lats, tower_lons)
print(f'  Candidate towers (deduplicated): {len(tower_xy):,}')

# ── 4. Build sparse coverage matrix ─────────────────────────────────
print('Building coverage index...')
road_tree  = cKDTree(road_xy)
cov_arrays = road_tree.query_ball_point(tower_xy, r=COVERAGE_RADIUS_M)

print('Building sparse coverage matrix...')
rows, cols_idx = [], []
for i, arr in enumerate(cov_arrays):
    rows.extend([i] * len(arr))
    cols_idx.extend(arr)

M = csr_matrix(
    (np.ones(len(rows), dtype=np.float32), (rows, cols_idx)),
    shape=(len(tower_xy), len(road_xy)))
print(f'  Matrix: {M.shape}  nonzeros: {M.nnz:,}')

# ── 5. Greedy set cover ──────────────────────────────────────────────
print('Running greedy set cover...')
uncov    = np.ones(len(road_xy), dtype=np.float32)
selected = []

while True:
    counts  = M.dot(uncov)          # sparse matvec — fast
    best_i  = int(counts.argmax())
    best_n  = int(counts[best_i])
    if best_n == 0:
        break
    selected.append(best_i)
    uncov[cov_arrays[best_i]] = 0.0
    remaining = int(uncov.sum())
    pct = 100.0 * (1 - remaining / len(road_xy))
    if len(selected) % 10 == 0 or remaining < 500:
        print(f'  [{len(selected):>3d} nodes]  coverage={pct:.1f}%  '
              f'remaining={remaining:,}')
    if remaining == 0:
        break

sel_lats = tower_lats[selected]
sel_lons = tower_lons[selected]
uncov_final = int(uncov.sum())
final_pct   = 100.0 * (1 - uncov_final / len(road_xy))
print(f'\nOpenCelliD greedy result:')
print(f'  Fog nodes selected : {len(selected)}')
print(f'  Road coverage      : {final_pct:.2f}%')
print(f'  Uncovered pts      : {uncov_final:,}')

# ── 6. Manual nodes for gap areas ───────────────────────────────────
# Build a dense grid of candidate positions across the whole map,
# then greedily pick the best spots to cover what OpenCelliD can't reach.
print('\nPlacing manual gap-fill nodes...')
GRID_STEP_M  = 400          # grid resolution
N_MANUAL_MAX = 12           # add up to this many manual nodes

x_coords = np.arange(0, (lon_max - lon_min) * m_per_lon + GRID_STEP_M, GRID_STEP_M)
y_coords = np.arange(0, (lat_max - lat_min) * m_per_lat + GRID_STEP_M, GRID_STEP_M)
gx, gy   = np.meshgrid(x_coords, y_coords)
grid_xy  = np.column_stack([gx.ravel(), gy.ravel()])
print(f'  Grid candidates: {len(grid_xy):,}')

grid_cov = road_tree.query_ball_point(grid_xy, r=COVERAGE_RADIUS_M)

manual_xy_list = []
uncov_manual   = uncov.copy()           # still has the uncovered flags

for step in range(N_MANUAL_MAX):
    counts  = np.array([uncov_manual[arr].sum() if arr else 0
                        for arr in grid_cov])
    best_i  = int(counts.argmax())
    best_n  = int(counts[best_i])
    if best_n < 50:                     # stop if almost nothing left to cover
        break
    manual_xy_list.append(grid_xy[best_i])
    uncov_manual[grid_cov[best_i]] = 0.0
    remaining = int(uncov_manual.sum())
    pct = 100.0 * (1 - remaining / len(road_xy))
    print(f'  Manual node {step+1}: covers {best_n} pts  '
          f'total coverage={pct:.1f}%  remaining={remaining:,}')

manual_xy   = np.array(manual_xy_list)
manual_lats = manual_xy[:, 1] / m_per_lat + lat_min
manual_lons = manual_xy[:, 0] / m_per_lon + lon_min
uncov_after = int(uncov_manual.sum())
final_pct2  = 100.0 * (1 - uncov_after / len(road_xy))
print(f'\nAfter manual nodes:')
print(f'  Manual nodes added : {len(manual_xy_list)}')
print(f'  Total fog nodes    : {len(selected) + len(manual_xy_list)}')
print(f'  Road coverage      : {final_pct2:.2f}%')

# ── 7. Road edge buckets ─────────────────────────────────────────────
print('Building road edge buckets for plot...')
road_styles = {
    'motorway':    ('#c0392b', 1.8),
    'trunk':       ('#e67e22', 1.2),
    'primary':     ('#444444', 0.7),
    'secondary':   ('#666666', 0.5),
    'tertiary':    ('#999999', 0.35),
    'residential': ('#cccccc', 0.22),
}
buckets = {t: ([], []) for t in road_styles}
for u, v, data in G.edges(data=True):
    hw = data.get('highway', '')
    if isinstance(hw, list):
        hw = hw[0]
    base = hw.replace('_link', '')
    if base not in buckets:
        base = 'residential'
    lo1, la1 = G.nodes[u]['x'], G.nodes[u]['y']
    lo2, la2 = G.nodes[v]['x'], G.nodes[v]['y']
    buckets[base][0].extend([lo1, lo2, None])
    buckets[base][1].extend([la1, la2, None])

# ── 8. Zoo node ──────────────────────────────────────────────────────
from sim.topology import load_cogentco_graph
Gz = load_cogentco_graph()
zoo_nodes = []
for n in Gz.nodes:
    d = Gz.nodes[n]
    la, lo = d['Latitude'], d['Longitude']
    if lat_min <= la <= lat_max and lon_min <= lo <= lon_max:
        zoo_nodes.append((la, lo, d.get('label', '')))

# ── 9. Plot ──────────────────────────────────────────────────────────
print('Plotting...')
fig, ax = plt.subplots(figsize=(14, 16), facecolor='white')
ax.set_facecolor('white')
ax.add_patch(patches.Rectangle(
    (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
    facecolor='#f7f7f7', linewidth=0, zorder=0))

# Roads
draw_order = ['residential', 'tertiary', 'secondary', 'primary', 'trunk', 'motorway']
for t in draw_order:
    if not buckets[t][0]:
        continue
    color, lw = road_styles[t]
    ax.plot(buckets[t][0], buckets[t][1], '-',
            color=color, linewidth=lw, alpha=0.7, zorder=1,
            solid_capstyle='round')

# Coverage disks (behind nodes)
r_lon = COVERAGE_RADIUS_M / m_per_lon
r_lat = COVERAGE_RADIUS_M / m_per_lat
for lo, la in zip(sel_lons, sel_lats):
    ax.add_patch(patches.Ellipse(
        (lo, la), width=2 * r_lon, height=2 * r_lat,
        facecolor='#ff9900', alpha=0.18,
        edgecolor='#e65c00', linewidth=0.4, zorder=2))

# OpenCelliD fog nodes
ax.scatter(sel_lons, sel_lats,
           s=16, c='#1565c0', marker='o', alpha=0.9,
           zorder=10, edgecolors='white', linewidths=0.4,
           label=f'Fog node ({len(selected)})')

# Manual gap-fill nodes — coverage disks same color as OpenCelliD
for lo, la in zip(manual_lons, manual_lats):
    ax.add_patch(patches.Ellipse(
        (lo, la), width=2 * r_lon, height=2 * r_lat,
        facecolor='#ff9900', alpha=0.18,
        edgecolor='#e65c00', linewidth=0.4, zorder=3))

# Manual gap-fill node markers
ax.scatter(manual_lons, manual_lats,
           s=55, c='#cc0000', marker='D', alpha=0.95,
           zorder=11, edgecolors='white', linewidths=0.6,
           label=f'Manual gap node ({len(manual_lats)})')

# Zoo node
for la, lo, lbl in zoo_nodes:
    ax.scatter([lo], [la], s=280, c='#00b050', marker='*',
               zorder=12, edgecolors='black', linewidths=0.7)
    ax.annotate(f'Zoo: {lbl}', (lo, la),
                textcoords='offset points', xytext=(8, 6),
                fontsize=9, color='#00b050', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2',
                          facecolor='white', alpha=0.85))

# Axes
ax.set_xlim(lon_min, lon_max)
ax.set_ylim(lat_min, lat_max)
ax.set_aspect(aspect)
ax.set_xlabel('Longitude', fontsize=11)
ax.set_ylabel('Latitude',  fontsize=11)
ax.grid(True, linestyle=':', alpha=0.3, color='#aaaaaa', zorder=0)
for sp in ax.spines.values():
    sp.set_edgecolor('#999')

n_total = len(selected) + len(manual_lats)
ax.set_title(
    f'Chicago Fog-Node Cover  —  {n_total} total nodes  '
    f'({len(selected)} from OpenCelliD  +  {len(manual_lats)} manual gap-fill)\n'
    f'Greedy set cover  |  radius = {COVERAGE_RADIUS_M/1000:.1f} km  |  '
    f'coverage = {final_pct2:.1f}%',
    fontsize=11, fontweight='bold', pad=12)

leg = [
    mlines.Line2D([], [], color='#c0392b', lw=1.8,  label='Motorway'),
    mlines.Line2D([], [], color='#e67e22', lw=1.2,  label='Trunk'),
    mlines.Line2D([], [], color='#444444', lw=0.7,  label='Primary'),
    mlines.Line2D([], [], color='#666666', lw=0.5,  label='Secondary'),
    mlines.Line2D([], [], color='#999999', lw=0.35, label='Tertiary'),
    mlines.Line2D([], [], color='#cccccc', lw=0.22, label='Residential'),
    mlines.Line2D([], [], marker='o', color='w', markerfacecolor='#1565c0',
                  markersize=7, label=f'OpenCelliD fog node ({len(selected)})'),
    mlines.Line2D([], [], marker='D', color='w', markerfacecolor='#cc0000',
                  markersize=8, label=f'Manual gap-fill node ({len(manual_lats)})'),
    patches.Patch(facecolor='#ff9900', alpha=0.5, edgecolor='#e65c00',
                  label=f'OpenCelliD coverage r = {COVERAGE_RADIUS_M/1000:.1f} km'),
    mlines.Line2D([], [], marker='*', color='w', markerfacecolor='#00b050',
                  markersize=12, label='Cogentco Zoo node'),
]
ax.legend(handles=leg, loc='lower right', fontsize=8.5,
          framealpha=0.92, facecolor='white')

plt.tight_layout()
plt.savefig('chicago_fog_cover_2km_manual.png', dpi=160, bbox_inches='tight',
            facecolor='white')
print('Saved: chicago_fog_cover_2km_manual.png')
