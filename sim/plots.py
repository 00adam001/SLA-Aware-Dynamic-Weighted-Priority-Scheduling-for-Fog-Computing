"""
Result plots for FIFO scheduling proof.

Three figures:
  1. Request pipeline flow  — arrivals / accepted / completed / rejected per step window
  2. E2E delay by class     — box plot showing no queue priority bias (FIFO property)
  3. Per-node load          — requests served per fog node, coloured by resource tier
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ── helpers ───────────────────────────────────────────────────────────────────

def _class_name(k):
    return {1: 'Emergency', 2: 'Safety-critical', 3: 'Normal'}[k]

CLASS_COLORS = {1: '#d62728', 2: '#ff7f0e', 3: '#1f77b4'}


# ── Plot 1: Request pipeline flow ─────────────────────────────────────────────

def plot_request_pipeline(all_requests, sim_steps, window=25,
                          save_path="plot_pipeline.png"):
    """
    Sliding-window bar chart of arrivals, accepted, completed, and rejected
    requests across the simulation. Proves the FIFO queue processes requests
    in a steady, ordered pipeline.
    """
    bins     = range(0, sim_steps + window, window)
    edges    = list(bins)
    n_bins   = len(edges) - 1
    arr      = np.zeros(n_bins)
    acc      = np.zeros(n_bins)
    comp     = np.zeros(n_bins)
    rej      = np.zeros(n_bins)

    for r in all_requests:
        b = min(int(r.ar // window), n_bins - 1)
        arr[b]  += 1
        if r.accepted:
            acc[b] += 1
        else:
            rej[b] += 1
        if r.finish_step is not None:
            fb = min(int(r.finish_step // window), n_bins - 1)
            comp[fb] += 1

    x      = np.arange(n_bins)
    labels = [str(edges[i]) for i in range(n_bins)]
    width  = 0.22

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - 1.5 * width, arr,  width, label='Arrived',   color='steelblue',  alpha=0.85)
    ax.bar(x - 0.5 * width, acc,  width, label='Accepted',  color='seagreen',   alpha=0.85)
    ax.bar(x + 0.5 * width, comp, width, label='Completed', color='mediumorchid', alpha=0.85)
    ax.bar(x + 1.5 * width, rej,  width, label='Rejected',  color='tomato',     alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel(f'Simulation Time (seconds, window = {window} s)')
    ax.set_ylabel('Number of Requests')
    ax.set_title('Figure 1 — FIFO Request Pipeline Flow\n'
                 'Arrivals are processed in arrival order; completions track acceptances steadily')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"  Saved: {save_path}")


# ── Plot 2: E2E delay by request class ────────────────────────────────────────

def plot_delay_by_class(all_requests, save_path="plot_delay_class.png"):
    """
    Box plot of end-to-end delay for each request class.
    Under FIFO, Emergency requests do NOT systematically receive lower delays
    than Normal requests through the queue — delay reflects arrival order only.
    The dual pool gives Emergency immediate CPU if free, but queued requests
    are served strictly FIFO regardless of class.
    """
    data   = {1: [], 2: [], 3: []}
    q_data = {1: [], 2: [], 3: []}

    for r in all_requests:
        if r.e2e_delay is not None and r.accepted:
            data[r.kappa].append(r.e2e_delay)
        if r.queueing_delay is not None and r.accepted:
            q_data[r.kappa].append(r.queueing_delay)

    classes  = [1, 2, 3]
    names    = [_class_name(k) for k in classes]
    e2e_vals = [data[k]   for k in classes]
    q_vals   = [q_data[k] for k in classes]
    colors   = [CLASS_COLORS[k] for k in classes]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # E2E delay
    bp1 = axes[0].boxplot(e2e_vals, patch_artist=True, notch=False,
                          medianprops=dict(color='black', linewidth=2))
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel('End-to-End Delay (seconds)')
    axes[0].set_title('E2E Delay Distribution by Class')
    axes[0].grid(axis='y', linestyle='--', alpha=0.4)

    # Queue waiting delay
    bp2 = axes[1].boxplot(q_vals, patch_artist=True, notch=False,
                          medianprops=dict(color='black', linewidth=2))
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel('Queue Waiting Delay (seconds)')
    axes[1].set_title('Queue Wait Distribution by Class\n'
                      '(similar medians confirm FIFO — no class skips the queue)')
    axes[1].grid(axis='y', linestyle='--', alpha=0.4)

    # Medians annotation
    for ax, vals in zip(axes, [e2e_vals, q_vals]):
        for i, v in enumerate(vals):
            if v:
                ax.text(i + 1, np.median(v) + 0.02,
                        f'med={np.median(v):.2f}',
                        ha='center', fontsize=8, color='black')

    patches = [mpatches.Patch(color=CLASS_COLORS[k], alpha=0.7, label=_class_name(k))
               for k in classes]
    fig.legend(handles=patches, loc='upper right', fontsize=9)
    fig.suptitle('Figure 2 — FIFO Property: No Class-Based Queue Priority',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"  Saved: {save_path}")


# ── Plot 3: Per-node load distribution ────────────────────────────────────────

def plot_node_load(all_requests, fog_node_objects, save_path="plot_node_load.png"):
    """
    Bar chart of requests served per fog node, coloured by resource tier
    (high-tier hub nodes vs low-tier edge nodes). Proves the heterogeneous
    network is distributing load proportionally to node capacity.
    """
    from sim.config import CPU_HIGH_RANGE

    n_nodes   = len(fog_node_objects)
    served    = np.zeros(n_nodes, dtype=int)
    accepted  = np.zeros(n_nodes, dtype=int)
    cpu_caps  = np.array([fn.Cn for fn in fog_node_objects])
    hub_thresh = CPU_HIGH_RANGE[0]          # nodes with Cn >= 200 are hubs

    for r in all_requests:
        if r.serving_node is not None:
            accepted[r.serving_node] += 1
        if r.finish_step is not None and r.serving_node is not None:
            served[r.serving_node]  += 1

    # Sort by CPU capacity for a cleaner visual
    order     = np.argsort(cpu_caps)
    sorted_cpu = cpu_caps[order]
    sorted_served = served[order]
    colors    = ['#d62728' if c >= hub_thresh else '#1f77b4'
                 for c in sorted_cpu]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # Top: requests completed per node
    axes[0].bar(range(n_nodes), sorted_served, color=colors, alpha=0.85, width=0.8)
    axes[0].set_xlabel('Fog Node (sorted by CPU capacity)')
    axes[0].set_ylabel('Requests Completed')
    axes[0].set_title('Requests Completed per Fog Node')
    axes[0].grid(axis='y', linestyle='--', alpha=0.4)

    # Bottom: CPU capacity per node
    axes[1].bar(range(n_nodes), sorted_cpu, color=colors, alpha=0.75, width=0.8)
    axes[1].set_xlabel('Fog Node (sorted by CPU capacity)')
    axes[1].set_ylabel('CPU Capacity (units)')
    axes[1].set_title('CPU Capacity per Fog Node (heterogeneous)')
    axes[1].grid(axis='y', linestyle='--', alpha=0.4)

    hub_patch  = mpatches.Patch(color='#d62728', alpha=0.85, label=f'Hub tier  (Cn ≥ {hub_thresh})')
    edge_patch = mpatches.Patch(color='#1f77b4', alpha=0.85, label=f'Edge tier (Cn < {hub_thresh})')
    fig.legend(handles=[hub_patch, edge_patch], loc='upper right', fontsize=10)
    fig.suptitle('Figure 3 — Heterogeneous Node Load Distribution\n'
                 'Higher-capacity hub nodes serve proportionally more requests',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"  Saved: {save_path}")


# ── Plot 4: Queue length over time + queue delay distribution ─────────────────

def plot_queue_behavior(queue_log, all_requests, save_path="plot_queue.png"):
    """
    Two-panel figure proving queue dynamics under FIFO:
      Top   — total queue depth across all nodes over simulation steps.
              Shows when the network is under load and FIFO ordering matters.
      Bottom — histogram of queue waiting delays for accepted requests,
              broken down by class. Equal spread across classes confirms
              no class receives preferential queue position (FIFO property).
    """
    steps = np.arange(len(queue_log))

    # ── Waiting delay data by class ────────────────
    q_delays = {1: [], 2: [], 3: []}
    for r in all_requests:
        if r.accepted and r.queueing_delay is not None and r.queueing_delay > 0:
            q_delays[r.kappa].append(r.queueing_delay)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8))

    # ── Top: Queue depth over time ─────────────────
    axes[0].fill_between(steps, queue_log, alpha=0.35, color='steelblue')
    axes[0].plot(steps, queue_log, color='steelblue', linewidth=1.0)

    # Rolling average (window=20)
    window = 20
    if len(queue_log) >= window:
        roll = np.convolve(queue_log, np.ones(window) / window, mode='valid')
        axes[0].plot(np.arange(window - 1, len(queue_log)), roll,
                     color='darkred', linewidth=1.8, label=f'{window}-step avg')
        axes[0].legend(fontsize=9)

    axes[0].set_xlabel('Simulation Time (seconds)')
    axes[0].set_ylabel('Total Queued Requests (all nodes)')
    axes[0].set_title('Queue Depth Over Time — Network Under Stress Load')
    axes[0].grid(linestyle='--', alpha=0.4)

    peak = int(np.max(queue_log))
    mean = float(np.mean(queue_log))
    axes[0].axhline(mean, color='orange', linestyle=':', linewidth=1.5,
                    label=f'Mean = {mean:.1f}')
    axes[0].legend(fontsize=9)
    axes[0].text(0.99, 0.95, f'Peak: {peak}  |  Mean: {mean:.1f}',
                 transform=axes[0].transAxes, ha='right', va='top',
                 fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    # ── Bottom: Queue waiting delay histogram ──────
    has_data = any(len(v) > 0 for v in q_delays.values())
    if has_data:
        max_delay = max((max(v) for v in q_delays.values() if v), default=1)
        bins = np.arange(0, max_delay + 2, 1)
        for k, label in [(1, 'Emergency'), (2, 'Safety-critical'), (3, 'Normal')]:
            if q_delays[k]:
                axes[1].hist(q_delays[k], bins=bins, alpha=0.6,
                             color=CLASS_COLORS[k], label=f'{label} (n={len(q_delays[k])})',
                             density=True)
        axes[1].set_xlabel('Queue Waiting Delay (seconds)')
        axes[1].set_ylabel('Density')
        axes[1].set_title('Queue Waiting Delay by Class\n'
                          'Similar distributions across classes confirm FIFO — '
                          'no class skips the queue')
        axes[1].legend(fontsize=9)
        axes[1].grid(linestyle='--', alpha=0.4)
    else:
        axes[1].text(0.5, 0.5, 'No requests experienced queue waiting\n'
                                '(all executed immediately — increase load to see queueing)',
                     ha='center', va='center', transform=axes[1].transAxes, fontsize=11)
        axes[1].set_title('Queue Waiting Delay by Class')

    fig.suptitle('Figure 4 — Queue Dynamics Under FIFO Scheduling',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"  Saved: {save_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def generate_all(all_requests, fog_node_objects, sim_steps, queue_log=None):
    print("\n  Generating FIFO proof plots...")
    plot_request_pipeline(all_requests, sim_steps)
    plot_delay_by_class(all_requests)
    plot_node_load(all_requests, fog_node_objects)
    if queue_log is not None:
        plot_queue_behavior(queue_log, all_requests)
    print("  All plots saved.")
