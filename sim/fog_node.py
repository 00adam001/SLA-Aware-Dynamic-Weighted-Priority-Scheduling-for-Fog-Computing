"""
FogNode — stateful fog RSU with heterogeneous resources, dual capacity
pool, and two-stage admission control with neighbor RSU fallback.

Dual pool:
  C_main = (1 - δ) * Cn   — general requests
  C_res  =      δ  * Cn   — reserved for Emergency (κ=1) requests

Admission flow (matches flowchart):
  1. Check time feasibility + resource availability on primary node
  2. If primary can handle it → admit
  3. If primary cannot → try each immediate graph neighbor
  4. If a neighbor can handle it → admit there
  5. If no neighbor can help → hard reject (record reason from primary failure)
"""

import numpy as np
from collections import deque
from sim.config import RESERVED_POOL_RATIO, QUEUE_MAX, PROPAGATION_SPEED


class FogNode:

    def __init__(self, node_id: int, x: float, y: float,
                 cpu_capacity: float, proc_rate: float):
        self.node_id = node_id
        self.x       = x
        self.y       = y

        # ── Capacity ──────────────────────────────────
        self.Cn    = cpu_capacity
        self.mu_n  = proc_rate          # CPU units processed per step

        delta         = RESERVED_POOL_RATIO
        self.C_main   = (1.0 - delta) * self.Cn
        self.C_res    = delta * self.Cn

        self.U_main   = 0.0             # current main-pool utilisation
        self.U_res    = 0.0             # current reserved-pool utilisation

        # ── Bandwidth ─────────────────────────────────
        self.bw_capacity = 0.0         # set by create_fog_nodes from incident edges
        self.U_bw        = 0.0         # current bandwidth utilisation (Mb/s)

        # ── Queue & execution ─────────────────────────
        self.queue     = deque()        # waiting requests (FIFO; no priority score)
        self.executing = []             # requests currently being processed

        # ── Neighbor RSU IDs (set by create_fog_nodes) ───
        self.neighbor_ids = []          # immediate graph neighbors

        # ── Counters ──────────────────────────────────
        self.n_accepted        = 0
        self.n_rejected_time   = 0     # hard-rejected: time infeasible at all RSUs
        self.n_rejected_cpu    = 0     # hard-rejected: no RSU had capacity
        self.n_rerouted        = 0     # admitted at a neighbor after primary failed
        self.completed         = []    # all finished Request objects

    # ── Geometry ──────────────────────────────────────

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y])

    # ── Capacity helpers ──────────────────────────────

    @property
    def rho(self) -> float:
        """Instantaneous CPU load ratio ρn(t) — eq. (3)."""
        return (self.U_main + self.U_res) / self.Cn if self.Cn > 0 else 0.0

    @property
    def A_main(self) -> float:
        return max(0.0, self.C_main - self.U_main)

    @property
    def A_res(self) -> float:
        return max(0.0, self.C_res - self.U_res)

    @property
    def A_bw(self) -> float:
        return max(0.0, self.bw_capacity - self.U_bw)

    # ── Admission control ─────────────────────────────

    def _queue_backlog(self) -> float:
        return sum(r.total_cpu for r in self.queue)

    def _predicted_finish(self, request, current_step: int) -> float:
        """Predicted completion time — eq. (22)."""
        backlog  = self._queue_backlog()
        slowdown = max(1.0 - self.rho, 0.01)
        return current_step + (backlog + request.total_cpu) / (self.mu_n * slowdown)

    # ── Side-effect-free feasibility checks ──────────

    def _time_feasible(self, request, current_step: int) -> bool:
        """Stage 1 check — no state changes."""
        return self._predicted_finish(request, current_step) <= request.deadline

    def _resource_available(self, request) -> bool:
        """Stage 2 check — no state changes. CPU pool + bandwidth both required."""
        pool_free = self.A_res if request.is_critical else self.A_main
        cpu_ok = pool_free >= request.total_cpu or len(self.queue) < QUEUE_MAX
        bw_ok  = self.A_bw >= request.br
        return cpu_ok and bw_ok

    # ── Admission ─────────────────────────────────────

    def admit(self, request, current_step: int, dist_m: float) -> bool:
        """
        Admit *request* at this node (caller has already verified feasibility).
        Sets request metadata, starts execution or enqueues, increments counters.
        """
        # Communication delay: transmission (sr/br) + propagation (dist/c) — eq. (17-18)
        tx_delay_s            = request.sr / request.br          # Mb / Mbps = seconds
        prop_delay_s          = dist_m / PROPAGATION_SPEED       # metres / (m/s) = seconds
        request.comm_delay_ms = (tx_delay_s + prop_delay_s) * 1000.0
        request.serving_node  = self.node_id

        # Consume bandwidth for this request's lifetime
        self.U_bw += request.br

        pool_free = self.A_res if request.is_critical else self.A_main
        if pool_free >= request.total_cpu:
            self._start_execution(request, current_step)
        else:
            self.queue.append(request)

        request.accepted = True
        self.n_accepted += 1
        return True

    def admit_with_fallback(self, request, current_step: int,
                            vehicle_pos: np.ndarray,
                            fog_node_objects: list) -> bool:
        """
        Full admission flow with neighbor RSU fallback (flowchart).

        1. Check primary node (self) — if feasible, admit here.
        2. If primary fails, check each immediate graph neighbor in order.
           First neighbor that passes both checks admits the request.
        3. If no node can admit, hard-reject and record the reason from
           the primary node's failure (time or cpu).
        """
        primary_dist = float(np.linalg.norm(vehicle_pos - self.position))

        # ── Step 1: Try primary ───────────────────────
        time_ok = self._time_feasible(request, current_step)
        res_ok  = self._resource_available(request)
        if time_ok and res_ok:
            return self.admit(request, current_step, primary_dist)

        # ── Step 2: Try immediate neighbors ──────────
        for nbr_id in self.neighbor_ids:
            nbr      = fog_node_objects[nbr_id]
            nbr_dist = float(np.linalg.norm(vehicle_pos - nbr.position))
            if nbr._time_feasible(request, current_step) and \
               nbr._resource_available(request):
                nbr.admit(request, current_step, nbr_dist)
                self.n_rerouted += 1        # primary tracks reroutes it caused
                return True

        # ── Step 3: Hard reject ───────────────────────
        if not time_ok:
            self.n_rejected_time   += 1
            request.rejected_reason = 'time'
        else:
            self.n_rejected_cpu    += 1
            request.rejected_reason = 'cpu'
        request.accepted = False
        return False

    # ── Execution ─────────────────────────────────────

    def _start_execution(self, request, current_step: int):
        request.start_step  = current_step
        steps_needed        = max(1, int(np.ceil(request.total_cpu / self.mu_n)))
        request.finish_step = current_step + steps_needed

        if request.is_critical:
            self.U_res  += request.total_cpu
        else:
            self.U_main += request.total_cpu

        self.executing.append(request)

    def step(self, current_step: int) -> list:
        """
        Advance the fog node by one simulation step.
        Completes finished requests, frees their capacity, and dispatches
        the next queued request if resources allow.
        Returns the list of requests completed this step.
        """
        done, running = [], []
        for req in self.executing:
            if current_step >= req.finish_step:
                done.append(req)
                if req.is_critical:
                    self.U_res  -= req.total_cpu
                else:
                    self.U_main -= req.total_cpu
                self.U_bw -= req.br          # release bandwidth
            else:
                running.append(req)
        self.executing = running
        self.completed.extend(done)

        # Dispatch queued requests (greedy: fill available pool capacity)
        changed = True
        while changed and self.queue:
            changed = False
            req       = self.queue[0]
            pool_free = self.A_res if req.is_critical else self.A_main
            if pool_free >= req.total_cpu:
                self.queue.popleft()
                self._start_execution(req, current_step)
                changed = True

        return done


# ── Factory ───────────────────────────────────────────

def create_fog_nodes(G) -> list:
    """
    Build a FogNode for every node in graph *G*, reading cpu_capacity
    and proc_rate attributes set by topology.assign_resources().
    Stores immediate graph neighbor IDs on each node for fallback routing.
    Returns a list ordered by node ID.
    """
    nodes = []
    for n in sorted(G.nodes):
        d  = G.nodes[n]
        fn = FogNode(
            node_id      = n,
            x            = d['x'],
            y            = d['y'],
            cpu_capacity = d['cpu_capacity'],
            proc_rate    = d['proc_rate'],
        )
        fn.neighbor_ids = list(set(G.successors(n)))

        # Bandwidth capacity = minimum incident edge bandwidth (bottleneck constraint)
        edge_bws = (
            [G.edges[n, v].get('bandwidth_mbps', 0.0) for _, v in G.out_edges(n)] +
            [G.edges[u, n].get('bandwidth_mbps', 0.0) for u, _ in G.in_edges(n)]
        )
        fn.bw_capacity = min(edge_bws) if edge_bws else 1000.0

        nodes.append(fn)
    return nodes
