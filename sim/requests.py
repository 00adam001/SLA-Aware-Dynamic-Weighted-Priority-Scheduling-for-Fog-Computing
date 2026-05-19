"""
Request model for Vehicular Fog Computing simulation.

Each vehicle generates service requests that are offloaded to fog nodes.
A request carries an ordered VNF chain (SFC), resource demands, a priority
class, and an SFC-derived deadline (eq. 6 from the paper).

Request classes:  1 = Emergency  |  2 = Safety-critical  |  3 = Normal
"""

import numpy as np
from sim.config import (
    REQUEST_RATE, REQUEST_CLASS_PROBS,
    VNF_CHAIN_MIN, VNF_CHAIN_MAX, VNF_CPU_RANGE,
    INPUT_DATA_RANGE, BW_DEMAND_RANGE,
    DEADLINE_EMERGENCY, DEADLINE_SAFETY, DEADLINE_NORMAL,
)

_CLASS_DEADLINES = {
    1: DEADLINE_EMERGENCY,
    2: DEADLINE_SAFETY,
    3: DEADLINE_NORMAL,
}


class VNF:
    """A single Virtual Network Function within a service chain."""

    __slots__ = ('vnf_id', 'cpu_demand', 'max_time')

    def __init__(self, vnf_id: int, cpu_demand: float):
        self.vnf_id    = vnf_id
        self.cpu_demand = cpu_demand
        # Max tolerable processing time allocated to this VNF (used in deadline eq. 6)
        self.max_time  = cpu_demand * 2.0


class Request:
    """
    Service request tuple r = (Fr, br, ar, sr, κr, Lr) — eq. (5).

    Fr   : ordered VNF chain
    br   : bandwidth demand (Mb/s)
    ar   : arrival step
    sr   : input data size (units)
    kappa: request class (1=Emergency, 2=Safety, 3=Normal)
    Lr   : index of next unexecuted VNF (0 on arrival)
    """

    _counter = 0

    def __init__(self, vehicle_id: int, step: int,
                 vnf_chain: list, bw_demand: float,
                 data_size: float, req_class: int):
        Request._counter += 1
        self.req_id      = Request._counter
        self.vehicle_id  = vehicle_id
        self.Fr          = vnf_chain        # list[VNF]
        self.br          = bw_demand
        self.ar          = step
        self.sr          = data_size
        self.kappa       = req_class
        self.Lr          = 0                # chain execution index

        # Total CPU demand (fixed at creation, used for capacity accounting)
        self.total_cpu   = sum(v.cpu_demand for v in vnf_chain)

        # Deadline derived from SFC max tolerable times — eq. (6)
        self.deadline    = step + _CLASS_DEADLINES[req_class]

        # Outcome tracking (set by FogNode)
        self.accepted         = False
        self.rejected_reason  = None   # 'time' | 'cpu'
        self.start_step       = None
        self.finish_step      = None
        self.serving_node     = None
        self.comm_delay_ms    = 0.0

    # ── Properties ──────────────────────────────────────

    @property
    def is_critical(self) -> bool:
        return self.kappa == 1

    @property
    def queueing_delay(self):
        """Steps spent waiting in queue before execution started."""
        if self.start_step is None:
            return None
        return self.start_step - self.ar

    @property
    def processing_delay(self):
        """Steps spent in active execution."""
        if self.finish_step is None or self.start_step is None:
            return None
        return self.finish_step - self.start_step

    @property
    def e2e_delay(self):
        """Total end-to-end delay (steps + comm component) — eq. (20)."""
        if self.processing_delay is None:
            return None
        return (self.queueing_delay
                + self.processing_delay
                + self.comm_delay_ms / 1000.0)

    @property
    def met_deadline(self) -> bool:
        if self.finish_step is None:
            return False
        return self.finish_step <= self.deadline

    def __repr__(self):
        cls = {1: 'Emergency', 2: 'Safety', 3: 'Normal'}[self.kappa]
        return (f"Request({self.req_id}, V{self.vehicle_id}, "
                f"{cls}, cpu={self.total_cpu:.0f}, dl={self.deadline})")


# ── Generator ───────────────────────────────────────────

def generate_requests(vehicle, step: int, rng) -> list:
    """
    Stochastically generate 0 or 1 request for *vehicle* at *step*.
    Returns a list (empty or single-element).
    """
    if rng.random() > REQUEST_RATE:
        return []

    kappa     = int(rng.choice([1, 2, 3], p=REQUEST_CLASS_PROBS))
    chain_len = int(rng.integers(VNF_CHAIN_MIN, VNF_CHAIN_MAX + 1))
    vnfs      = [VNF(i, float(rng.integers(*VNF_CPU_RANGE)))
                 for i in range(chain_len)]
    bw        = float(rng.integers(*BW_DEMAND_RANGE))
    data      = float(rng.integers(*INPUT_DATA_RANGE))

    return [Request(vehicle.vid, step, vnfs, bw, data, kappa)]
