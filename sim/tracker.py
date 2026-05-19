"""
Coverage & handover tracker — verifies all vehicles stay in range
and logs every handover event when a vehicle switches fog nodes.
"""

import csv
import numpy as np

from collections import Counter
from sim.nodes import is_in_coverage, nearest_node


class HandoverEvent:
    """A single handover: vehicle switches from one fog node to another."""

    def __init__(self, step, vehicle_id, from_node, to_node, distance):
        self.step = step
        self.vehicle_id = vehicle_id
        self.from_node = from_node
        self.to_node = to_node
        self.distance = distance  # distance to new node at handover time

    def __repr__(self):
        return (f"Step {self.step}: Vehicle {self.vehicle_id} "
                f"N{self.from_node} -> N{self.to_node} (dist={self.distance:.0f}m)")


class CoverageTracker:
    """Records coverage proof and handover events across all timesteps."""

    def __init__(self, zoo_coverage_before=None, n_micro_fog=0):
        self.total_checks = 0
        self.violations = 0
        self.step_log = []            # (step, all_covered: bool)
        self.vehicle_nodes = []       # per-step list of (node_idx, distance)
        self.handovers = []           # list of HandoverEvent
        self.handovers_per_step = []  # count per step
        # Road coverage stats (set at construction from pre-simulation check)
        self.zoo_road_coverage = zoo_coverage_before   # fraction 0-1
        self.n_micro_fog = n_micro_fog

    def check_step(self, step, vehicles, fog_nodes, fog_radii):
        """
        Verify coverage and detect handovers at this timestep.
        fog_radii: scalar (uniform) or 1-D numpy array of per-node radii.
        Returns True if every vehicle is within range.
        """
        all_covered = True
        connections = []
        step_handovers = 0

        for v in vehicles:
            self.total_checks += 1
            pos = v.position

            # Coverage check (supports per-node radii array)
            in_range = is_in_coverage(pos, fog_nodes, fog_radii)
            if not in_range:
                self.violations += 1
                all_covered = False
                print(f"  !! VIOLATION step {step}: Vehicle {v.vid} "
                      f"at ({pos[0]:.1f}, {pos[1]:.1f}) OUT OF RANGE")

            # Find nearest fog node
            best_idx, best_dist = nearest_node(pos, fog_nodes)
            connections.append((best_idx, best_dist))

            # Handover detection
            prev_node = v.connected_fog_node
            if prev_node is not None and best_idx != prev_node:
                event = HandoverEvent(step, v.vid, prev_node, best_idx, best_dist)
                self.handovers.append(event)
                step_handovers += 1

            v.connected_fog_node = best_idx

        self.step_log.append((step, all_covered))
        self.vehicle_nodes.append(connections)
        self.handovers_per_step.append(step_handovers)
        return all_covered

    def track_requests(self, all_requests: list, fog_node_objects: list):
        """Store request and fog-node data for reporting. Call after simulation loop."""
        self.all_requests      = all_requests
        self.fog_node_objects  = fog_node_objects

    def _request_stats(self):
        """Compute request summary stats. Returns a dict."""
        reqs = getattr(self, 'all_requests', [])
        if not reqs:
            return {}

        total      = len(reqs)
        accepted   = [r for r in reqs if r.accepted]
        completed  = [r for r in accepted if r.finish_step is not None]
        rejected_t = [r for r in reqs if r.rejected_reason == 'time']
        rejected_c = [r for r in reqs if r.rejected_reason == 'cpu']

        by_class = {1: 'Emergency', 2: 'Safety', 3: 'Normal'}
        class_counts = {label: sum(1 for r in reqs if r.kappa == k)
                        for k, label in by_class.items()}

        deadline_met = [r for r in completed if r.met_deadline]
        e2e_delays   = [r.e2e_delay for r in completed if r.e2e_delay is not None]

        return {
            'total':            total,
            'accepted':         len(accepted),
            'acceptance_rate':  len(accepted) / total if total else 0,
            'rejected_time':    len(rejected_t),
            'rejected_cpu':     len(rejected_c),
            'completed':        len(completed),
            'deadline_met':     len(deadline_met),
            'deadline_sat_rate': len(deadline_met) / len(completed) if completed else 0,
            'avg_e2e':          float(np.mean(e2e_delays)) if e2e_delays else 0,
            'avg_queue_delay':  float(np.mean([r.queueing_delay for r in completed
                                               if r.queueing_delay is not None])) if completed else 0,
            'avg_proc_delay':   float(np.mean([r.processing_delay for r in completed
                                               if r.processing_delay is not None])) if completed else 0,
            'class_counts':     class_counts,
        }

    def print_report(self):
        """Print coverage proof + handover + request summary."""
        total_steps = len(self.step_log)
        covered_steps = sum(1 for _, ok in self.step_log if ok)

        print("\n" + "=" * 60)
        print("  COVERAGE PROOF REPORT")
        print("=" * 60)

        # Road coverage summary (from pre-simulation check)
        if self.zoo_road_coverage is not None:
            print(f"  Zoo-only road coverage    : {self.zoo_road_coverage * 100:.1f}%")
            print(f"  Micro-fog nodes added     : {self.n_micro_fog}")
            if self.n_micro_fog > 0:
                print("  → Micro-fog fills remaining road gaps")
        print()

        print(f"  Total timesteps checked   : {total_steps}")
        print(f"  Steps with full coverage  : {covered_steps}")
        print(f"  Steps with violations     : {total_steps - covered_steps}")
        print(f"  Total vehicle checks      : {self.total_checks}")
        print(f"  Total violations          : {self.violations}")
        print(f"  Coverage rate             : {covered_steps / total_steps * 100:.2f}%")

        if self.violations == 0:
            print("\n  PROOF: ALL vehicles were within at least one")
            print("     fog node's range at EVERY timestep.")
        else:
            print("\n  SOME vehicles left coverage (see above).")

        # Handover summary
        print("\n" + "-" * 60)
        print("  HANDOVER REPORT")
        print("-" * 60)
        print(f"  Total handovers           : {len(self.handovers)}")
        if total_steps > 0:
            print(f"  Avg handovers per step    : {len(self.handovers) / total_steps:.2f}")

        from collections import Counter
        veh_counts = Counter(h.vehicle_id for h in self.handovers)
        if veh_counts:
            print(f"  Most handovers (vehicle)  : Vehicle {veh_counts.most_common(1)[0][0]} "
                  f"({veh_counts.most_common(1)[0][1]} handovers)")
            print(f"  Avg handovers per vehicle : {len(self.handovers) / max(len(veh_counts), 1):.1f}")

        if self.handovers:
            print(f"\n  Last 10 handover events:")
            for h in self.handovers[-10:]:
                print(f"    {h}")

        # Request summary
        s = self._request_stats()
        if s:
            print("\n" + "-" * 60)
            print("  REQUEST / ADMISSION REPORT")
            print("-" * 60)
            print(f"  Total requests generated  : {s['total']}")
            print(f"  Accepted                  : {s['accepted']}  "
                  f"({s['acceptance_rate'] * 100:.1f}%)")
            print(f"  Rejected (time)           : {s['rejected_time']}")
            print(f"  Rejected (CPU/queue full) : {s['rejected_cpu']}")
            print(f"  Completed                 : {s['completed']}")
            print(f"  Deadline satisfaction     : {s['deadline_met']} / {s['completed']}  "
                  f"({s['deadline_sat_rate'] * 100:.1f}%)")
            print(f"  Avg E2E delay             : {s['avg_e2e']:.2f} s")
            print(f"  Avg queueing delay        : {s['avg_queue_delay']:.2f} s")
            print(f"  Avg processing delay      : {s['avg_proc_delay']:.2f} s")
            cc = s['class_counts']
            print(f"  By class — Emergency: {cc['Emergency']}  "
                  f"Safety: {cc['Safety']}  Normal: {cc['Normal']}")
            fns = getattr(self, 'fog_node_objects', [])
            total_rerouted = sum(fn.n_rerouted for fn in fns)
            if total_rerouted > 0:
                print(f"  Rerouted to neighbor RSU     : {total_rerouted}")

        print("=" * 60)

    def save_logs(self, n_zoo, n_micro, zoo_radius_km, micro_radius_km,
                  num_vehicles, area_w, area_h,
                  summary_file="simulation_summary.csv",
                  handover_file="handover_log.csv",
                  step_file="step_log.csv",
                  request_file="request_log.csv"):
        """Save all logs to CSV files."""
        total_steps = len(self.step_log)
        covered_steps = sum(1 for _, ok in self.step_log if ok)
        veh_counts = Counter(h.vehicle_id for h in self.handovers)

        # ── 1. Summary table ──────────────────────────
        with open(summary_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Metric", "Value"])
            w.writerow(["Area (m)", f"{area_w:.0f} x {area_h:.0f}"])
            w.writerow(["Zoo Core Fog Nodes", n_zoo])
            w.writerow(["Zoo Service Radius (km)", zoo_radius_km])
            w.writerow(["Micro-fog Access Nodes", n_micro])
            w.writerow(["Micro-fog Radius (km)", micro_radius_km])
            if self.zoo_road_coverage is not None:
                w.writerow(["Zoo-only Road Coverage (%)",
                            f"{self.zoo_road_coverage * 100:.1f}"])
            w.writerow(["Vehicles", num_vehicles])
            w.writerow(["Simulation Steps", total_steps])
            w.writerow(["Steps with Full Coverage", covered_steps])
            w.writerow(["Steps with Violations", total_steps - covered_steps])
            w.writerow(["Total Vehicle Checks", self.total_checks])
            w.writerow(["Total Violations", self.violations])
            w.writerow(["Coverage Rate (%)", f"{covered_steps / total_steps * 100:.2f}"])
            w.writerow(["Total Handovers", len(self.handovers)])
            w.writerow(["Avg Handovers/Step", f"{len(self.handovers) / max(total_steps, 1):.2f}"])
            w.writerow(["Avg Handovers/Vehicle", f"{len(self.handovers) / max(len(veh_counts), 1):.1f}"])
            if veh_counts:
                top = veh_counts.most_common(1)[0]
                w.writerow(["Most Handovers (Vehicle)", f"Vehicle {top[0]} ({top[1]})"])
        print(f"  Summary  -> {summary_file}")

        # ── 2. Per-step log ───────────────────────────
        with open(step_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Step", "All_Covered", "Handovers_This_Step"])
            for i, (step, ok) in enumerate(self.step_log):
                ho = self.handovers_per_step[i] if i < len(self.handovers_per_step) else 0
                w.writerow([step, int(ok), ho])
        print(f"  Step log -> {step_file}")

        # ── 3. Handover event log ─────────────────────
        with open(handover_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Step", "Vehicle_ID", "From_Node", "To_Node", "Distance_m"])
            for h in self.handovers:
                w.writerow([h.step, h.vehicle_id, h.from_node, h.to_node, f"{h.distance:.1f}"])
        print(f"  Handovers -> {handover_file}")

        # ── 4. Request event log ──────────────────────
        reqs = getattr(self, 'all_requests', [])
        if reqs:
            s = self._request_stats()
            # Append request summary rows to the summary file
            with open(summary_file, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Total Requests", s['total']])
                w.writerow(["Accepted Requests", s['accepted']])
                w.writerow(["Acceptance Rate (%)", f"{s['acceptance_rate'] * 100:.2f}"])
                w.writerow(["Rejected (time)", s['rejected_time']])
                w.writerow(["Rejected (CPU/queue)", s['rejected_cpu']])
                w.writerow(["Completed Requests", s['completed']])
                w.writerow(["Deadline Satisfaction (%)", f"{s['deadline_sat_rate'] * 100:.2f}"])
                w.writerow(["Avg E2E Delay (steps)", f"{s['avg_e2e']:.2f}"])
                w.writerow(["Avg Queueing Delay (steps)", f"{s['avg_queue_delay']:.2f}"])
                w.writerow(["Avg Processing Delay (steps)", f"{s['avg_proc_delay']:.2f}"])

            with open(request_file, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Req_ID", "Vehicle_ID", "Class", "Arrival_Step",
                            "Deadline", "Accepted", "Rejected_Reason",
                            "Serving_Node", "Start_Step", "Finish_Step",
                            "Total_CPU", "Data_Size", "BW_Demand",
                            "Queue_Delay", "Proc_Delay", "E2E_Delay",
                            "Met_Deadline", "Comm_Delay_ms"])
                for r in reqs:
                    w.writerow([
                        r.req_id, r.vehicle_id, r.kappa, r.ar,
                        r.deadline, int(r.accepted), r.rejected_reason or '',
                        r.serving_node if r.serving_node is not None else '',
                        r.start_step if r.start_step is not None else '',
                        r.finish_step if r.finish_step is not None else '',
                        f"{r.total_cpu:.1f}", f"{r.sr:.1f}", f"{r.br:.1f}",
                        r.queueing_delay if r.queueing_delay is not None else '',
                        r.processing_delay if r.processing_delay is not None else '',
                        f"{r.e2e_delay:.3f}" if r.e2e_delay is not None else '',
                        int(r.met_deadline),
                        f"{r.comm_delay_ms:.4f}",
                    ])
            print(f"  Requests -> {request_file}")

    @property
    def is_perfect(self):
        return self.violations == 0
