"""
Plots only real data — nothing manually placed.

Sources:
  Roads      : chicago_roads_l4.graphml   (OSM via osmnx)
  OSM towers : Overpass API               (OSM crowd-mapped comm. towers)
  LTE towers : opencellid_us.csv          (OpenCelliD crowd-sourced measurements)
  Zoo node   : Cogentco.graphml           (Internet Topology Zoo)
"""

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

# ── Bounding box (from data extent, not manually set) ─
print('Loading road network...')
G = ox.load_graphml('chicago_roads_l4.graphml')

# Derive bbox directly from the road graph node coordinates
all_lats = np.array([G.nodes[n]['y'] for n in G.nodes])
all_lons = np.array([G.nodes[n]['x'] for n in G.nodes])
lat_min, lat_max = all_lats.min(), all_lats.max()
lon_min, lon_max = all_lons.min(), all_lons.max()
lat_mid  = (lat_min + lat_max) / 2
aspect   = 1.0 / np.cos(np.radians(lat_mid))
km_lon   = 111.0 * np.cos(np.radians(lat_mid))
km_lat   = 111.0
width_km  = (lon_max - lon_min) * km_lon
height_km = (lat_max - lat_min) * km_lat
print(f'  Road graph extent: {width_km:.1f} km x {height_km:.1f} km')
print(f'  Nodes: {G.number_of_nodes():,}   Edges: {G.number_of_edges():,}')

# Bucket edges by road type
road_styles = {
    'motorway':    ('#c0392b', 2.0),
    'trunk':       ('#e67e22', 1.3),
    'primary':     ('#444444', 0.8),
    'secondary':   ('#666666', 0.55),
    'tertiary':    ('#999999', 0.40),
    'residential': ('#cccccc', 0.25),
}
buckets = {t: ([], []) for t in road_styles}
for u, v, data in G.edges(data=True):
    hw = data.get('highway', '')
    if isinstance(hw, list):
        hw = hw[0]
    base = hw.replace('_link', '')
    if base not in buckets:
        base = 'residential'
    lo1 = G.nodes[u]['x']; la1 = G.nodes[u]['y']
    lo2 = G.nodes[v]['x']; la2 = G.nodes[v]['y']
    buckets[base][0].extend([lo1, lo2, None])
    buckets[base][1].extend([la1, la2, None])

# ── OSM towers (Overpass) ─────────────────────────────
print('Fetching OSM towers from Overpass...')
query = (
    f'[out:json][timeout:30];'
    f'('
    f'node["man_made"="mast"]["tower:type"="communication"]'
    f'({lat_min:.4f},{lon_min:.4f},{lat_max:.4f},{lon_max:.4f});'
    f'node["man_made"="tower"]["tower:type"="communication"]'
    f'({lat_min:.4f},{lon_min:.4f},{lat_max:.4f},{lon_max:.4f});'
    f'node["man_made"="mast"]["communication:mobile_phone"]'
    f'({lat_min:.4f},{lon_min:.4f},{lat_max:.4f},{lon_max:.4f});'
    f');out body;'
)
url  = 'https://overpass-api.de/api/interpreter'
data = urllib.parse.urlencode({'data': query}).encode()
req  = urllib.request.Request(url, data=data, headers={'User-Agent': 'research-sim/1.0'})
resp = urllib.request.urlopen(req, timeout=40)
elems = json.loads(resp.read())['elements']
osm_lats = np.array([e['lat'] for e in elems])
osm_lons = np.array([e['lon'] for e in elems])
print(f'  OSM towers: {len(osm_lats)}')

# ── OpenCelliD LTE towers ─────────────────────────────
print('Loading OpenCelliD LTE towers...')
cols = ['radio','mcc','net','area','cell','unit',
        'lon','lat','range','samples','changeable','created','updated','averageSignal']
df = pd.read_csv('opencellid_us.csv', header=None, names=cols,
                 usecols=['radio','lat','lon','range'])
ocid = df[
    (df['radio'] == 'LTE') &
    (df['lat'] >= lat_min) & (df['lat'] <= lat_max) &
    (df['lon'] >= lon_min) & (df['lon'] <= lon_max)
].copy()
ocid_lats = ocid['lat'].values
ocid_lons = ocid['lon'].values
print(f'  OpenCelliD LTE towers: {len(ocid):,}')

# ── Cogentco Zoo node (from graphml data) ─────────────
print('Loading Cogentco Zoo nodes...')
from sim.topology import load_cogentco_graph
Gz = load_cogentco_graph()
# Only show Zoo nodes that actually fall within the road graph extent
zoo_in_region = []
for n in Gz.nodes:
    d = Gz.nodes[n]
    la, lo = d['Latitude'], d['Longitude']
    if lat_min <= la <= lat_max and lon_min <= lo <= lon_max:
        zoo_in_region.append((la, lo, d.get('label', '')))
print(f'  Zoo nodes within road extent: {len(zoo_in_region)}')
for la, lo, lbl in zoo_in_region:
    print(f'    {lbl}  lat={la:.4f}  lon={lo:.4f}')

# ── Draw function ─────────────────────────────────────
def draw_roads(ax):
    ax.set_facecolor('white')
    ax.add_patch(patches.Rectangle(
        (lon_min, lat_min), lon_max-lon_min, lat_max-lat_min,
        facecolor='#f7f7f7', linewidth=0, zorder=0))
    draw_order = ['residential','tertiary','secondary','primary','trunk','motorway']
    for t in draw_order:
        if not buckets[t][0]:
            continue
        color, lw = road_styles[t]
        ax.plot(buckets[t][0], buckets[t][1], '-',
                color=color, linewidth=lw, alpha=0.75,
                zorder=draw_order.index(t)+1, solid_capstyle='round')

def draw_zoo(ax):
    for la, lo, lbl in zoo_in_region:
        ax.scatter([lo], [la], s=250, c='#00b050', marker='*',
                   zorder=12, edgecolors='black', linewidths=0.7)
        ax.annotate(f'Zoo: {lbl}', (lo, la),
                    textcoords='offset points', xytext=(7, 6),
                    fontsize=8.5, color='#00b050', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2',
                              facecolor='white', alpha=0.85))

def style_ax(ax):
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect(aspect)
    ax.set_xlabel('Longitude', fontsize=10, color='black')
    ax.set_ylabel('Latitude',  fontsize=10, color='black')
    ax.tick_params(colors='black', labelsize=8)
    ax.grid(True, linestyle=':', alpha=0.3, color='#aaaaaa', zorder=0)
    for sp in ax.spines.values():
        sp.set_edgecolor('#999')

# ── Figure ────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 11),
                                facecolor='white')
fig.patch.set_facecolor('white')

# Left — OSM towers
draw_roads(ax1)
ax1.scatter(osm_lons, osm_lats,
            s=20, c='#e67e00', marker='^', alpha=0.9,
            zorder=10, label=f'OSM comm. towers  ({len(osm_lats)})')
draw_zoo(ax1)
style_ax(ax1)
ax1.set_title(
    f'OSM Communication Towers  —  {len(osm_lats)} towers\n'
    f'Source: OpenStreetMap (Overpass API)',
    fontsize=12, fontweight='bold', color='black', pad=10)
leg1 = (
    [mlines.Line2D([],[],color=c,lw=lw,label=t.capitalize())
     for t,(c,lw) in road_styles.items()] +
    [mlines.Line2D([],[],marker='^',color='k',markerfacecolor='#e67e00',
                   markersize=8, label=f'OSM tower ({len(osm_lats)})'),
     mlines.Line2D([],[],marker='*',color='k',markerfacecolor='#00b050',
                   markersize=12, label='Cogentco Zoo node')]
)
ax1.legend(handles=leg1, loc='lower right', fontsize=8,
           framealpha=0.88, facecolor='white', labelcolor='black')

# Right — OpenCelliD towers
draw_roads(ax2)
ax2.scatter(ocid_lons, ocid_lats,
            s=3, c='#d63080', alpha=0.55,
            zorder=10, marker='.', label=f'OpenCelliD LTE  ({len(ocid):,})')
draw_zoo(ax2)
style_ax(ax2)
ax2.set_title(
    f'OpenCelliD LTE Towers  —  {len(ocid):,} towers\n'
    f'Source: OpenCelliD (crowd-sourced LTE measurements)',
    fontsize=12, fontweight='bold', color='black', pad=10)
leg2 = (
    [mlines.Line2D([],[],color=c,lw=lw,label=t.capitalize())
     for t,(c,lw) in road_styles.items()] +
    [mlines.Line2D([],[],marker='.',color='k',markerfacecolor='#d63080',
                   markersize=9, label=f'OpenCelliD LTE ({len(ocid):,})'),
     mlines.Line2D([],[],marker='*',color='k',markerfacecolor='#00b050',
                   markersize=12, label='Cogentco Zoo node')]
)
ax2.legend(handles=leg2, loc='lower right', fontsize=8,
           framealpha=0.88, facecolor='white', labelcolor='black')

plt.suptitle(
    f'Chicago — OSM vs OpenCelliD Tower Data  '
    f'({width_km:.0f} km × {height_km:.0f} km from road graph extent)\n'
    f'Roads: OSM Level 4  |  {G.number_of_nodes():,} nodes  '
    f'{G.number_of_edges():,} edges  |  Zoo nodes shown only if within road extent',
    fontsize=12, fontweight='bold', color='black', y=1.01)

plt.tight_layout()
plt.savefig('chicago_data_only.png', dpi=160, bbox_inches='tight',
            facecolor='white')
print('Saved: chicago_data_only.png')
