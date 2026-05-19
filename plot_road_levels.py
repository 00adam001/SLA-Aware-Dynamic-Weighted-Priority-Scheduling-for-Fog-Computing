import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines
import osmnx as ox
import os

lat_min, lat_max = 41.64, 42.02
lon_min, lon_max = -87.94, -87.52

# Road level configs: (label, filter, cache_file, colors_dict)
levels = [
    (
        'Level 1 — Current\n(motorway + trunk + primary)',
        '["highway"~"motorway|trunk|primary"]',
        'chicago_roads.graphml',          # already cached
        {'motorway': '#e84545', 'trunk': '#f4a460', 'primary': '#888888'},
    ),
    (
        'Level 2 — Add secondary\n(+ secondary arterials)',
        '["highway"~"motorway|trunk|primary|secondary"]',
        'chicago_roads_l2.graphml',
        {'motorway': '#e84545', 'trunk': '#f4a460',
         'primary': '#888888', 'secondary': '#aad4f5'},
    ),
    (
        'Level 3 — Add tertiary\n(+ neighbourhood connectors)',
        '["highway"~"motorway|trunk|primary|secondary|tertiary"]',
        'chicago_roads_l3.graphml',
        {'motorway': '#e84545', 'trunk': '#f4a460', 'primary': '#888888',
         'secondary': '#aad4f5', 'tertiary': '#cceecc'},
    ),
    (
        'Level 4 — Full urban\n(+ residential streets)',
        '["highway"~"motorway|trunk|primary|secondary|tertiary|residential"]',
        'chicago_roads_l4.graphml',
        {'motorway': '#e84545', 'trunk': '#f4a460', 'primary': '#888888',
         'secondary': '#aad4f5', 'tertiary': '#cceecc', 'residential': '#e0e0e0'},
    ),
]

graphs = {}
print('Loading / downloading road networks...')
ox.settings.max_query_area_size = 25e12
for label, filt, cache, colors in levels:
    if os.path.exists(cache):
        G = ox.load_graphml(cache)
        print(f'  Cached  | nodes={G.number_of_nodes():>5,}  edges={G.number_of_edges():>6,}  | {label.split(chr(10))[0]}')
    else:
        print(f'  Downloading: {label.split(chr(10))[0]} ...')
        G = ox.graph_from_bbox(
            bbox=(lon_min, lat_min, lon_max, lat_max),
            custom_filter=filt, simplify=True, retain_all=False)
        ox.save_graphml(G, cache)
        print(f'  Done    | nodes={G.number_of_nodes():>5,}  edges={G.number_of_edges():>6,}')
    graphs[cache] = G

# ── Plot 2x2 grid ─────────────────────────────────────
import numpy as np
fig, axes = plt.subplots(2, 2, figsize=(18, 16))
axes = axes.flatten()

for idx, (label, filt, cache, colors) in enumerate(levels):
    ax  = axes[idx]
    G   = graphs[cache]
    ax.set_facecolor('#e8e8e8')
    ax.add_patch(patches.Rectangle(
        (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
        facecolor='#fafaf5', linewidth=0, zorder=0))

    # Draw edges by type — least important first so important ones render on top
    type_order = ['residential', 'tertiary', 'secondary', 'primary', 'trunk',
                  'motorway_link', 'trunk_link', 'primary_link', 'motorway']
    lw_map  = {'motorway': 2.2, 'trunk': 1.5, 'primary': 0.9,
                'secondary': 0.7, 'tertiary': 0.5, 'residential': 0.35}
    alpha_map = {'motorway': 1.0, 'trunk': 0.95, 'primary': 0.85,
                 'secondary': 0.80, 'tertiary': 0.75, 'residential': 0.6}

    edge_buckets = {t: ([], []) for t in colors}
    for u, v, data in G.edges(data=True):
        hw = data.get('highway', '')
        if isinstance(hw, list):
            hw = hw[0]
        # Normalise link types
        base = hw.replace('_link', '')
        if base not in colors:
            base = 'primary'
        lat1 = G.nodes[u]['y']; lon1 = G.nodes[u]['x']
        lat2 = G.nodes[v]['y']; lon2 = G.nodes[v]['x']
        edge_buckets[base][0].append(lon1); edge_buckets[base][0].append(lon2)
        edge_buckets[base][0].append(None)
        edge_buckets[base][1].append(lat1); edge_buckets[base][1].append(lat2)
        edge_buckets[base][1].append(None)

    for t in ['residential', 'tertiary', 'secondary', 'primary', 'trunk', 'motorway']:
        if t not in colors or not edge_buckets[t][0]:
            continue
        ax.plot(edge_buckets[t][0], edge_buckets[t][1], '-',
                color=colors[t],
                linewidth=lw_map.get(t, 0.5),
                alpha=alpha_map.get(t, 0.7),
                zorder=type_order.index(t) + 1,
                solid_capstyle='round')

    # Bbox border
    ax.add_patch(patches.Rectangle(
        (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
        linewidth=2, edgecolor='crimson', facecolor='none', zorder=20))

    lat_mid = (lat_min + lat_max) / 2
    ax.set_xlim(lon_min - 0.01, lon_max + 0.01)
    ax.set_ylim(lat_min - 0.015, lat_max + 0.01)
    ax.set_aspect(1.0 / np.cos(np.radians(lat_mid)))
    ax.set_xlabel('Longitude', fontsize=9)
    ax.set_ylabel('Latitude', fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.25, zorder=0)

    n, e = G.number_of_nodes(), G.number_of_edges()
    ax.set_title(f'{label}\n{n:,} nodes  |  {e:,} edges', fontsize=10, fontweight='bold')

    # Legend
    leg = [mlines.Line2D([], [], color=c, linewidth=lw_map.get(t, 1),
                          label=t.capitalize())
           for t, c in colors.items()]
    ax.legend(handles=leg, loc='lower right', fontsize=7.5, framealpha=0.9)

plt.suptitle('Chicago Road Network — OSM Detail Levels Compared',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('chicago_road_levels.png', dpi=150, bbox_inches='tight')
print('Saved: chicago_road_levels.png')
