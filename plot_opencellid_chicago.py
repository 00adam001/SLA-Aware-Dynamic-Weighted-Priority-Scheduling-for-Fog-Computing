import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines
import numpy as np
import osmnx as ox
import sys
sys.path.insert(0, '.')

# ── 1. Load LTE towers (Chicago bbox) ─────────────────
print('Loading OpenCelliD LTE towers...')
cols = ['radio','mcc','net','area','cell','unit',
        'lon','lat','range','samples','changeable','created','updated','averageSignal']
df = pd.read_csv('opencellid_us.csv', header=None, names=cols,
                 usecols=['radio','lat','lon','range'])

lat_min, lat_max = 41.64, 42.02
lon_min, lon_max = -87.94, -87.52

lte = df[df['radio'] == 'LTE']
chicago_lte = lte[
    (lte['lat'] >= lat_min) & (lte['lat'] <= lat_max) &
    (lte['lon'] >= lon_min) & (lte['lon'] <= lon_max)
].copy()
print(f'  LTE towers in Chicago bbox: {len(chicago_lte):,}')
print(f'  Avg coverage radius: {chicago_lte["range"].mean():.0f} m')

# ── 2. Roads ──────────────────────────────────────────
print('Loading road network...')
G_roads = ox.load_graphml('chicago_roads.graphml')
motorway_edges, trunk_edges, primary_edges = [], [], []
for u, v, data in G_roads.edges(data=True):
    hw = data.get('highway', '')
    if isinstance(hw, list):
        hw = hw[0]
    lat1 = G_roads.nodes[u]['y']; lon1 = G_roads.nodes[u]['x']
    lat2 = G_roads.nodes[v]['y']; lon2 = G_roads.nodes[v]['x']
    seg  = ([lon1, lon2], [lat1, lat2])
    if 'motorway' in hw:
        motorway_edges.append(seg)
    elif 'trunk' in hw:
        trunk_edges.append(seg)
    else:
        primary_edges.append(seg)

# ── 3. Zoo node ───────────────────────────────────────
from sim.topology import load_cogentco_graph
Gz = load_cogentco_graph()
zoo_lat, zoo_lon = None, None
for n in Gz.nodes:
    if 'chicago' in Gz.nodes[n].get('label', '').lower():
        zoo_lat = Gz.nodes[n]['Latitude']
        zoo_lon = Gz.nodes[n]['Longitude']
        break

# ── 4. Figure ─────────────────────────────────────────
lat_mid   = (lat_min + lat_max) / 2
aspect    = 1.0 / np.cos(np.radians(lat_mid))
km_lon    = 111.0 * np.cos(np.radians(lat_mid))
km_lat    = 111.0
width_km  = (lon_max - lon_min) * km_lon
height_km = (lat_max - lat_min) * km_lat

fig, axes = plt.subplots(1, 2, figsize=(20, 10))

for ax_idx, ax in enumerate(axes):
    ax.set_facecolor('#e8e8e8')
    ax.add_patch(patches.Rectangle(
        (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
        linewidth=0, facecolor='#fafaf5', zorder=0))

    # Roads
    for lons, lats in primary_edges:
        ax.plot(lons, lats, '-', color='#cccccc', linewidth=0.5, alpha=0.8, zorder=1)
    for lons, lats in trunk_edges:
        ax.plot(lons, lats, '-', color='#f4a460', linewidth=1.2, alpha=0.9, zorder=2)
    for lons, lats in motorway_edges:
        ax.plot(lons, lats, '-', color='#e84545', linewidth=2.0, alpha=1.0, zorder=3)

    # Zoo coverage disk
    zoo_r_km = 15.0
    ax.add_patch(patches.Ellipse(
        (zoo_lon, zoo_lat),
        width=2 * zoo_r_km / km_lon, height=2 * zoo_r_km / km_lat,
        linewidth=2, edgecolor='#2e7d32', facecolor='#a5d6a7',
        alpha=0.20, zorder=4, linestyle='--'))

    # Zoo node
    ax.scatter([zoo_lon], [zoo_lat], s=250, c='#2e7d32',
               marker='*', zorder=7, edgecolors='white', linewidths=0.8)
    ax.annotate('Zoo core\n(Chicago PoP)',
                (zoo_lon, zoo_lat), textcoords='offset points',
                xytext=(8, 8), fontsize=8, color='#2e7d32', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    # Landmarks
    landmarks = {
        'Downtown': (41.882, -87.629),
        "O'Hare":  (41.978, -87.904),
        'Midway':  (41.786, -87.752),
    }
    for name, (lat, lon) in landmarks.items():
        ax.plot(lon, lat, 'D', color='#333333', markersize=4, zorder=6)
        ax.annotate(name, (lon, lat), textcoords='offset points',
                    xytext=(4, 3), fontsize=7.5, color='#333333')

    # Bbox border
    ax.add_patch(patches.Rectangle(
        (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
        linewidth=2, edgecolor='crimson', facecolor='none', zorder=8))

    ax.set_xlim(lon_min - 0.01, lon_max + 0.01)
    ax.set_ylim(lat_min - 0.015, lat_max + 0.01)
    ax.set_aspect(aspect)
    ax.set_xlabel('Longitude', fontsize=10)
    ax.set_ylabel('Latitude', fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.3, zorder=0)

# ── Left panel: ALL 3,695 towers ──────────────────────
ax = axes[0]
ax.scatter(chicago_lte['lon'], chicago_lte['lat'],
           s=3, c='#1565c0', alpha=0.35, zorder=5, marker='.')
ax.set_title(
    f'ALL LTE towers  ({len(chicago_lte):,} towers)\n'
    f'Every OpenCelliD LTE record in Chicago bbox',
    fontsize=11, fontweight='bold')

leg0 = [
    mlines.Line2D([], [], color='#e84545', lw=2, label='Motorway'),
    mlines.Line2D([], [], color='#f4a460', lw=1.5, label='Trunk'),
    mlines.Line2D([], [], color='#cccccc', lw=1, label='Primary'),
    mlines.Line2D([], [], marker='.', color='w', markerfacecolor='#1565c0',
                  markersize=6, label=f'LTE towers ({len(chicago_lte):,})'),
    mlines.Line2D([], [], marker='*', color='w', markerfacecolor='#2e7d32',
                  markersize=11, label='Zoo core'),
]
ax.legend(handles=leg0, loc='lower right', fontsize=8, framealpha=0.9)

# ── Right panel: UNIQUE locations (deduplicated) ───────
# Many towers share the same physical mast — deduplicate to ~100m grid
chicago_lte['lat_r'] = (chicago_lte['lat'] * 1000).round() / 1000   # ~100m bins
chicago_lte['lon_r'] = (chicago_lte['lon'] * 1000).round() / 1000
dedup = chicago_lte.drop_duplicates(subset=['lat_r', 'lon_r'])
print(f'  Unique locations (~100m grid): {len(dedup):,}')

ax = axes[1]
ax.scatter(dedup['lon_r'], dedup['lat_r'],
           s=6, c='#c62828', alpha=0.55, zorder=5, marker='.')
ax.set_title(
    f'Deduplicated locations  ({len(dedup):,} unique sites)\n'
    f'~100m grid — one point per physical mast location',
    fontsize=11, fontweight='bold')

leg1 = [
    mlines.Line2D([], [], color='#e84545', lw=2, label='Motorway'),
    mlines.Line2D([], [], color='#f4a460', lw=1.5, label='Trunk'),
    mlines.Line2D([], [], color='#cccccc', lw=1, label='Primary'),
    mlines.Line2D([], [], marker='.', color='w', markerfacecolor='#c62828',
                  markersize=7, label=f'Unique sites ({len(dedup):,})'),
    mlines.Line2D([], [], marker='*', color='w', markerfacecolor='#2e7d32',
                  markersize=11, label='Zoo core'),
]
ax.legend(handles=leg1, loc='lower right', fontsize=8, framealpha=0.9)

plt.suptitle(
    f'OpenCelliD LTE Tower Density — Chicago ({width_km:.0f} km x {height_km:.0f} km)\n'
    f'Left: all {len(chicago_lte):,} records  |  Right: {len(dedup):,} unique physical sites',
    fontsize=13, fontweight='bold', y=1.01)

plt.tight_layout()
plt.savefig('chicago_opencellid_density.png', dpi=160, bbox_inches='tight')
print('Saved: chicago_opencellid_density.png')
