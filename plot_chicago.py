import urllib.request, urllib.parse, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines
import numpy as np
import osmnx as ox
import sys
sys.path.insert(0, '.')

# ── 1. Roads ──────────────────────────────────────────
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
print(f'  Motorway: {len(motorway_edges)}  Trunk: {len(trunk_edges)}  Primary: {len(primary_edges)}')

# ── 2. Towers ─────────────────────────────────────────
print('Fetching towers from Overpass...')
query = (
    '[out:json][timeout:30];'
    '('
    'node["man_made"="mast"]["tower:type"="communication"](41.64,-87.94,42.02,-87.52);'
    'node["man_made"="tower"]["tower:type"="communication"](41.64,-87.94,42.02,-87.52);'
    'node["man_made"="mast"]["communication:mobile_phone"](41.64,-87.94,42.02,-87.52);'
    ');out body;'
)
url   = 'https://overpass-api.de/api/interpreter'
data  = urllib.parse.urlencode({'data': query}).encode()
req   = urllib.request.Request(url, data=data, headers={'User-Agent': 'research-sim/1.0'})
resp  = urllib.request.urlopen(req, timeout=40)
elems = json.loads(resp.read())['elements']
tower_lats = [e['lat'] for e in elems]
tower_lons = [e['lon'] for e in elems]
print(f'  Towers: {len(tower_lats)}')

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
lat_min, lat_max = 41.64, 42.02
lon_min, lon_max = -87.94, -87.52
lat_mid   = (lat_min + lat_max) / 2
aspect    = 1.0 / np.cos(np.radians(lat_mid))
km_lon    = 111.0 * np.cos(np.radians(lat_mid))
km_lat    = 111.0
width_km  = (lon_max - lon_min) * km_lon
height_km = (lat_max - lat_min) * km_lat

fig, ax = plt.subplots(figsize=(12, 11))
ax.set_facecolor('#e8e8e8')

# Region background
ax.add_patch(patches.Rectangle(
    (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
    linewidth=0, facecolor='#fafaf5', zorder=0))

# Roads
for lons, lats in primary_edges:
    ax.plot(lons, lats, '-', color='#bbbbbb', linewidth=0.6, alpha=0.9, zorder=1)
for lons, lats in trunk_edges:
    ax.plot(lons, lats, '-', color='#f4a460', linewidth=1.4, alpha=0.95, zorder=2)
for lons, lats in motorway_edges:
    ax.plot(lons, lats, '-', color='#e84545', linewidth=2.2, alpha=1.0, zorder=3)

# Zoo coverage disk
zoo_r_km = 15.0
ax.add_patch(patches.Ellipse(
    (zoo_lon, zoo_lat),
    width=2 * zoo_r_km / km_lon, height=2 * zoo_r_km / km_lat,
    linewidth=2, edgecolor='#2e7d32', facecolor='#a5d6a7',
    alpha=0.22, zorder=4, linestyle='--'))

# Towers
ax.scatter(tower_lons, tower_lats,
           s=16, c='#1565c0', marker='^', alpha=0.85, zorder=5)

# Zoo node
ax.scatter([zoo_lon], [zoo_lat], s=300, c='#2e7d32',
           marker='*', zorder=7, edgecolors='white', linewidths=0.8)
ax.annotate('Cogentco Chicago PoP\n(Zoo core  r=15 km)',
            (zoo_lon, zoo_lat), textcoords='offset points',
            xytext=(10, 10), fontsize=8.5, color='#2e7d32', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.8))

# Landmarks
landmarks = {
    'Downtown / The Loop': (41.882, -87.629),
    "O'Hare Airport":      (41.978, -87.904),
    'Midway Airport':      (41.786, -87.752),
    'Wrigley Field':       (41.948, -87.655),
    'Univ. of Chicago':    (41.789, -87.600),
}
for name, (lat, lon) in landmarks.items():
    inside = lat_min <= lat <= lat_max and lon_min <= lon <= lon_max
    c = '#111111' if inside else '#999999'
    ax.plot(lon, lat, 'D', color=c, markersize=5, zorder=6)
    ax.annotate(name, (lon, lat), textcoords='offset points',
                xytext=(5, 3), fontsize=7.5, color=c)

# Bbox border
ax.add_patch(patches.Rectangle(
    (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
    linewidth=2.5, edgecolor='crimson', facecolor='none', zorder=8))

# Legend
leg = [
    mlines.Line2D([], [], color='#e84545', linewidth=2.5, label='Motorway  (I-90, I-94, I-290...)'),
    mlines.Line2D([], [], color='#f4a460', linewidth=1.8, label='Trunk road'),
    mlines.Line2D([], [], color='#bbbbbb', linewidth=1.2, label='Primary road'),
    mlines.Line2D([], [], marker='^', color='w', markerfacecolor='#1565c0',
                  markersize=7, label=f'OSM comm. towers  ({len(tower_lats)})'),
    mlines.Line2D([], [], marker='*', color='w', markerfacecolor='#2e7d32',
                  markersize=13, label='Cogentco Zoo core  (Chicago PoP)'),
    patches.Patch(facecolor='#a5d6a7', edgecolor='#2e7d32', alpha=0.6,
                  linestyle='--', label='Zoo service radius  (15 km)'),
]
ax.legend(handles=leg, loc='lower right', fontsize=8.5, framealpha=0.93)

# Axes
pad = 0.02
ax.set_xlim(lon_min - pad, lon_max + pad)
ax.set_ylim(lat_min - pad * 1.5, lat_max + pad)
ax.set_aspect(aspect)
ax.set_xlabel('Longitude', fontsize=11)
ax.set_ylabel('Latitude', fontsize=11)
ax.set_title(
    f'Chicago Study Region  ({width_km:.0f} km x {height_km:.0f} km)\n'
    f'Roads: OSM motorway + trunk + primary  |  '
    f'Fog: 1 Cogentco Zoo core + {len(tower_lats)} OSM comm. towers',
    fontsize=12, fontweight='bold', pad=10)
ax.grid(True, linestyle=':', alpha=0.3, zorder=0)

# Dimension labels
ax.annotate(f'{width_km:.0f} km', xy=((lon_min + lon_max) / 2, lat_min),
            xytext=(0, -22), textcoords='offset points',
            ha='center', fontsize=10, color='crimson', fontweight='bold')
ax.annotate(f'{height_km:.0f} km', xy=(lon_max, (lat_min + lat_max) / 2),
            xytext=(14, 0), textcoords='offset points',
            va='center', fontsize=10, color='crimson', fontweight='bold')

plt.tight_layout()
plt.savefig('chicago_full_preview.png', dpi=160, bbox_inches='tight')
print('Saved: chicago_full_preview.png')
