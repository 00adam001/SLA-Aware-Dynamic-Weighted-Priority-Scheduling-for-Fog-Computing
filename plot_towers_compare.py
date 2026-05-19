import urllib.request, urllib.parse, json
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

lat_min, lat_max = 41.64, 42.02
lon_min, lon_max = -87.94, -87.52
lat_mid  = (lat_min + lat_max) / 2
aspect   = 1.0 / np.cos(np.radians(lat_mid))
km_lon   = 111.0 * np.cos(np.radians(lat_mid))
km_lat   = 111.0
width_km  = (lon_max - lon_min) * km_lon
height_km = (lat_max - lat_min) * km_lat

# ── 1. Level 4 roads ──────────────────────────────────
print('Loading Level 4 road network...')
G = ox.load_graphml('chicago_roads_l4.graphml')
print(f'  {G.number_of_nodes():,} nodes  {G.number_of_edges():,} edges')

road_colors = {
    'motorway':   ('#c0392b', 2.2),
    'trunk':      ('#e67e22', 1.5),
    'primary':    ('#555555', 0.9),
    'secondary':  ('#888888', 0.6),
    'tertiary':   ('#aaaaaa', 0.45),
    'residential':('#cccccc', 0.30),
}

print('Sorting edges by type...')
buckets = {t: ([], []) for t in road_colors}
for u, v, data in G.edges(data=True):
    hw = data.get('highway', '')
    if isinstance(hw, list):
        hw = hw[0]
    base = hw.replace('_link', '')
    if base not in buckets:
        base = 'residential'
    lon1 = G.nodes[u]['x']; lat1 = G.nodes[u]['y']
    lon2 = G.nodes[v]['x']; lat2 = G.nodes[v]['y']
    buckets[base][0].extend([lon1, lon2, None])
    buckets[base][1].extend([lat1, lat2, None])

# ── 2. OSM towers via Overpass ────────────────────────
print('Fetching OSM towers from Overpass...')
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
osm_lats = np.array([e['lat'] for e in elems])
osm_lons = np.array([e['lon'] for e in elems])
print(f'  OSM towers: {len(osm_lats)}')

# ── 3. OpenCelliD LTE towers ──────────────────────────
print('Loading OpenCelliD LTE towers...')
cols = ['radio','mcc','net','area','cell','unit',
        'lon','lat','range','samples','changeable','created','updated','averageSignal']
df = pd.read_csv('opencellid_us.csv', header=None, names=cols,
                 usecols=['radio','lat','lon','range'])
chicago_lte = df[
    (df['radio'] == 'LTE') &
    (df['lat'] >= lat_min) & (df['lat'] <= lat_max) &
    (df['lon'] >= lon_min) & (df['lon'] <= lon_max)
].copy()
# Deduplicate to unique physical sites
chicago_lte['lat_r'] = (chicago_lte['lat'] * 1000).round() / 1000
chicago_lte['lon_r'] = (chicago_lte['lon'] * 1000).round() / 1000
ocid_dedup = chicago_lte.drop_duplicates(subset=['lat_r','lon_r'])
print(f'  OpenCelliD raw: {len(chicago_lte):,}  |  unique sites: {len(ocid_dedup):,}')

# ── 4. Zoo node ───────────────────────────────────────
from sim.topology import load_cogentco_graph
Gz = load_cogentco_graph()
zoo_lat, zoo_lon = None, None
for n in Gz.nodes:
    if 'chicago' in Gz.nodes[n].get('label','').lower():
        zoo_lat = Gz.nodes[n]['Latitude']
        zoo_lon = Gz.nodes[n]['Longitude']
        break

# ── 5. Draw function ──────────────────────────────────
def draw_base(ax):
    ax.set_facecolor('#1a1a2e')
    ax.add_patch(patches.Rectangle(
        (lon_min, lat_min), lon_max-lon_min, lat_max-lat_min,
        facecolor='#16213e', linewidth=0, zorder=0))

    draw_order = ['residential','tertiary','secondary','primary','trunk','motorway']
    for t in draw_order:
        if t not in buckets or not buckets[t][0]:
            continue
        color, lw = road_colors[t]
        ax.plot(buckets[t][0], buckets[t][1], '-',
                color=color, linewidth=lw, alpha=0.7,
                zorder=draw_order.index(t)+1, solid_capstyle='round')

    # Zoo radius
    zoo_r_km = 15.0
    ax.add_patch(patches.Ellipse(
        (zoo_lon, zoo_lat),
        width=2*zoo_r_km/km_lon, height=2*zoo_r_km/km_lat,
        linewidth=1.5, edgecolor='#00e676', facecolor='#00e676',
        alpha=0.10, zorder=10, linestyle='--'))

    # Zoo node
    ax.scatter([zoo_lon],[zoo_lat], s=220, c='#00e676',
               marker='*', zorder=12, edgecolors='white', linewidths=0.6)
    ax.annotate('Zoo core\n(15 km r)', (zoo_lon, zoo_lat),
                textcoords='offset points', xytext=(8,8),
                fontsize=8, color='#00e676', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#16213e', alpha=0.8))

    # Landmarks
    for name, (la, lo) in [("O'Hare",(41.978,-87.904)),
                            ('Downtown',(41.882,-87.629)),
                            ('Midway',(41.786,-87.752))]:
        ax.plot(lo, la, 'D', color='#ffffff', markersize=4, zorder=13, alpha=0.7)
        ax.annotate(name,(lo,la), textcoords='offset points',
                    xytext=(4,3), fontsize=7.5, color='#ffffff', alpha=0.8)

    # Bbox border
    ax.add_patch(patches.Rectangle(
        (lon_min, lat_min), lon_max-lon_min, lat_max-lat_min,
        linewidth=2, edgecolor='#ff6b6b', facecolor='none', zorder=14))

    pad = 0.01
    ax.set_xlim(lon_min-pad, lon_max+pad)
    ax.set_ylim(lat_min-0.015, lat_max+pad)
    ax.set_aspect(aspect)
    ax.set_xlabel('Longitude', fontsize=10, color='white')
    ax.set_ylabel('Latitude',  fontsize=10, color='white')
    ax.tick_params(colors='white')
    ax.grid(True, linestyle=':', alpha=0.15, color='white', zorder=0)
    for spine in ax.spines.values():
        spine.set_edgecolor('#444444')


# ── 6. Figure ─────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 11),
                                facecolor='#0f0f23')
fig.patch.set_facecolor('#0f0f23')

# ── Left: OSM towers ──────────────────────────────────
draw_base(ax1)
ax1.scatter(osm_lons, osm_lats,
            s=18, c='#ffd700', marker='^', alpha=0.85, zorder=11,
            label=f'OSM comm. towers ({len(osm_lats)})')
ax1.set_title(
    f'OSM Communication Towers  ({len(osm_lats)} towers)\n'
    f'Source: OpenStreetMap Overpass API — manually mapped',
    fontsize=11, fontweight='bold', color='white', pad=10)

leg1 = [
    mlines.Line2D([],[],color='#c0392b',lw=2.2,label='Motorway'),
    mlines.Line2D([],[],color='#e67e22',lw=1.5,label='Trunk'),
    mlines.Line2D([],[],color='#555555',lw=0.9,label='Primary'),
    mlines.Line2D([],[],color='#888888',lw=0.6,label='Secondary'),
    mlines.Line2D([],[],color='#aaaaaa',lw=0.45,label='Tertiary'),
    mlines.Line2D([],[],color='#cccccc',lw=0.3,label='Residential'),
    mlines.Line2D([],[],marker='^',color='w',markerfacecolor='#ffd700',
                  markersize=7, label=f'OSM towers ({len(osm_lats)})'),
    mlines.Line2D([],[],marker='*',color='w',markerfacecolor='#00e676',
                  markersize=11, label='Cogentco Zoo core'),
]
ax1.legend(handles=leg1, loc='lower right', fontsize=8,
           framealpha=0.85, facecolor='#16213e', labelcolor='white')

# ── Right: OpenCelliD towers ──────────────────────────
draw_base(ax2)
ax2.scatter(ocid_dedup['lon_r'], ocid_dedup['lat_r'],
            s=4, c='#ff6ec7', alpha=0.60, zorder=11, marker='.')
ax2.set_title(
    f'OpenCelliD LTE Towers  ({len(ocid_dedup):,} unique sites)\n'
    f'Source: OpenCelliD crowd-sourced measurements — real LTE base stations',
    fontsize=11, fontweight='bold', color='white', pad=10)

leg2 = [
    mlines.Line2D([],[],color='#c0392b',lw=2.2,label='Motorway'),
    mlines.Line2D([],[],color='#e67e22',lw=1.5,label='Trunk'),
    mlines.Line2D([],[],color='#555555',lw=0.9,label='Primary'),
    mlines.Line2D([],[],color='#888888',lw=0.6,label='Secondary'),
    mlines.Line2D([],[],color='#aaaaaa',lw=0.45,label='Tertiary'),
    mlines.Line2D([],[],color='#cccccc',lw=0.3,label='Residential'),
    mlines.Line2D([],[],marker='.',color='w',markerfacecolor='#ff6ec7',
                  markersize=8, label=f'LTE towers ({len(ocid_dedup):,})'),
    mlines.Line2D([],[],marker='*',color='w',markerfacecolor='#00e676',
                  markersize=11, label='Cogentco Zoo core'),
]
ax2.legend(handles=leg2, loc='lower right', fontsize=8,
           framealpha=0.85, facecolor='#16213e', labelcolor='white')

plt.suptitle(
    f'Chicago Study Region ({width_km:.0f} km x {height_km:.0f} km)  —  '
    f'OSM vs OpenCelliD Tower Coverage\n'
    f'Road network: OSM Level 4 (motorway + trunk + primary + secondary + tertiary + residential)'
    f'  |  {G.number_of_nodes():,} nodes  {G.number_of_edges():,} edges',
    fontsize=13, fontweight='bold', color='white', y=1.01)

plt.tight_layout()
plt.savefig('chicago_towers_compare.png', dpi=160, bbox_inches='tight',
            facecolor='#0f0f23')
print('Saved: chicago_towers_compare.png')
