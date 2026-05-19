"""
Vehicular Fog Computing — Request Type Catalogue

Defines all named request types grouped by priority class.

Priority convention (this file):
    3 = Emergency        — life-critical, ms-level deadlines
    2 = Safety-Critical  — road-safety, sub-second deadlines
    1 = Normal           — non-critical, seconds-level deadlines

Each RequestType carries realistic resource and timing parameters
that can be fed directly into the Request / FogNode scheduler.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class RequestType:
    """
    Descriptor for one named request type.

    Attributes
    ----------
    name            : unique string identifier
    priority_class  : 3 = Emergency | 2 = Safety-Critical | 1 = Normal
    cpu_units       : CPU processing units required at the fog node
    data_size_mb    : uplink payload size (MB)
    deadline_ms     : maximum tolerable end-to-end latency (milliseconds)
    bandwidth_mbps  : wireless uplink bandwidth demand (Mbps)
    vnf_chain_len   : number of VNF stages in the service chain
    description     : one-line human-readable summary
    """
    name           : str
    priority_class : int
    cpu_units      : float
    data_size_mb   : float
    deadline_ms    : float
    bandwidth_mbps : float
    vnf_chain_len  : int
    description    : str

    @property
    def priority_label(self) -> str:
        return {3: 'Emergency', 2: 'Safety-Critical', 1: 'Normal'}[self.priority_class]

    def __repr__(self):
        return (f"RequestType({self.name}, class={self.priority_class} "
                f"[{self.priority_label}], dl={self.deadline_ms:.0f}ms)")


# ── Emergency  (priority_class = 3) ──────────────────────────────────
# Life-critical events; fog node must respond before collision windows.
# Tight deadlines, lightweight payloads, small VNF chains for speed.

EMERGENCY_SOS = RequestType(
    name           = 'EMERGENCY_SOS',
    priority_class = 3,
    cpu_units      = 5.0,
    data_size_mb   = 0.1,
    deadline_ms    = 100.0,
    bandwidth_mbps = 1.0,
    vnf_chain_len  = 2,
    description    = 'Distress signal with GPS location — broadcast to emergency services',
)

COLLISION_ALERT = RequestType(
    name           = 'COLLISION_ALERT',
    priority_class = 3,
    cpu_units      = 10.0,
    data_size_mb   = 0.5,
    deadline_ms    = 50.0,
    bandwidth_mbps = 5.0,
    vnf_chain_len  = 2,
    description    = 'Imminent collision detection — alert nearby vehicles and infrastructure',
)

ROAD_HAZARD_BROADCAST = RequestType(
    name           = 'ROAD_HAZARD_BROADCAST',
    priority_class = 3,
    cpu_units      = 6.0,
    data_size_mb   = 0.3,
    deadline_ms    = 100.0,
    bandwidth_mbps = 2.0,
    vnf_chain_len  = 2,
    description    = 'Hazard detected (debris, ice, accident) — V2X broadcast to region',
)

INCIDENT_UPLOAD = RequestType(
    name           = 'INCIDENT_UPLOAD',
    priority_class = 3,
    cpu_units      = 15.0,
    data_size_mb   = 5.0,
    deadline_ms    = 500.0,
    bandwidth_mbps = 20.0,
    vnf_chain_len  = 3,
    description    = 'Upload incident footage and sensor snapshot to emergency services',
)


# ── Safety-Critical  (priority_class = 2) ────────────────────────────
# Road-safety services; must complete within driver reaction windows.
# Moderate CPU and data; multi-stage VNF chains for perception/planning.

LANE_GUIDANCE = RequestType(
    name           = 'LANE_GUIDANCE',
    priority_class = 2,
    cpu_units      = 12.0,
    data_size_mb   = 0.8,
    deadline_ms    = 300.0,
    bandwidth_mbps = 5.0,
    vnf_chain_len  = 3,
    description    = 'AR overlay lane-keeping guidance computed at fog node',
)

NAVIGATION_REROUTING = RequestType(
    name           = 'NAVIGATION_REROUTING',
    priority_class = 2,
    cpu_units      = 20.0,
    data_size_mb   = 2.0,
    deadline_ms    = 1_000.0,
    bandwidth_mbps = 10.0,
    vnf_chain_len  = 4,
    description    = 'Dynamic route recalculation accounting for live traffic/incidents',
)

SPEED_LIMIT_AR = RequestType(
    name           = 'SPEED_LIMIT_AR',
    priority_class = 2,
    cpu_units      = 8.0,
    data_size_mb   = 0.2,
    deadline_ms    = 200.0,
    bandwidth_mbps = 2.0,
    vnf_chain_len  = 2,
    description    = 'Real-time AR speed-limit sign recognition and HUD display',
)

DROWSINESS_ALERT = RequestType(
    name           = 'DROWSINESS_ALERT',
    priority_class = 2,
    cpu_units      = 18.0,
    data_size_mb   = 1.5,
    deadline_ms    = 500.0,
    bandwidth_mbps = 8.0,
    vnf_chain_len  = 3,
    description    = 'Driver face/behaviour analysis for drowsiness or distraction',
)

SURROUND_VIEW = RequestType(
    name           = 'SURROUND_VIEW',
    priority_class = 2,
    cpu_units      = 25.0,
    data_size_mb   = 8.0,
    deadline_ms    = 200.0,
    bandwidth_mbps = 50.0,
    vnf_chain_len  = 4,
    description    = '360-degree multi-camera stitching for low-speed manoeuvring',
)

SCHOOL_ZONE_ADVISORY = RequestType(
    name           = 'SCHOOL_ZONE_ADVISORY',
    priority_class = 2,
    cpu_units      = 8.0,
    data_size_mb   = 0.3,
    deadline_ms    = 800.0,
    bandwidth_mbps = 3.0,
    vnf_chain_len  = 2,
    description    = 'Geofenced school-zone detection with speed and pedestrian alerts',
)

WEATHER_AWARE_ROUTING = RequestType(
    name           = 'WEATHER_AWARE_ROUTING',
    priority_class = 2,
    cpu_units      = 22.0,
    data_size_mb   = 3.0,
    deadline_ms    = 2_000.0,
    bandwidth_mbps = 15.0,
    vnf_chain_len  = 4,
    description    = 'Route planning adjusted for live weather (rain, ice, visibility)',
)

PARKING_DISCOVERY = RequestType(
    name           = 'PARKING_DISCOVERY',
    priority_class = 2,
    cpu_units      = 12.0,
    data_size_mb   = 2.0,
    deadline_ms    = 2_000.0,
    bandwidth_mbps = 8.0,
    vnf_chain_len  = 3,
    description    = 'Real-time parking-space availability query and reservation',
)


# ── Normal / Non-critical  (priority_class = 1) ───────────────────────
# Convenience and analytics services; tolerate multi-second delays.
# Heavier payloads and longer VNF chains are acceptable.

EV_CHARGER_BOOKING = RequestType(
    name           = 'EV_CHARGER_BOOKING',
    priority_class = 1,
    cpu_units      = 8.0,
    data_size_mb   = 1.0,
    deadline_ms    = 5_000.0,
    bandwidth_mbps = 5.0,
    vnf_chain_len  = 3,
    description    = 'Locate and reserve an EV charging slot en-route',
)

TOLLING_CHARGING = RequestType(
    name           = 'TOLLING_CHARGING',
    priority_class = 1,
    cpu_units      = 5.0,
    data_size_mb   = 0.2,
    deadline_ms    = 3_000.0,
    bandwidth_mbps = 2.0,
    vnf_chain_len  = 2,
    description    = 'Automated electronic toll payment and receipt logging',
)

TRIP_SUMMARY_ANALYTICS = RequestType(
    name           = 'TRIP_SUMMARY_ANALYTICS',
    priority_class = 1,
    cpu_units      = 30.0,
    data_size_mb   = 20.0,
    deadline_ms    = 30_000.0,
    bandwidth_mbps = 20.0,
    vnf_chain_len  = 5,
    description    = 'Post-trip telemetry aggregation: fuel, speed, emissions, route score',
)


# ── Catalogue ─────────────────────────────────────────────────────────

ALL_REQUEST_TYPES: List[RequestType] = [
    # Emergency
    EMERGENCY_SOS,
    COLLISION_ALERT,
    ROAD_HAZARD_BROADCAST,
    INCIDENT_UPLOAD,
    # Safety-Critical
    LANE_GUIDANCE,
    NAVIGATION_REROUTING,
    SPEED_LIMIT_AR,
    DROWSINESS_ALERT,
    SURROUND_VIEW,
    SCHOOL_ZONE_ADVISORY,
    WEATHER_AWARE_ROUTING,
    PARKING_DISCOVERY,
    # Normal
    EV_CHARGER_BOOKING,
    TOLLING_CHARGING,
    TRIP_SUMMARY_ANALYTICS,
]

BY_NAME: Dict[str, RequestType] = {rt.name: rt for rt in ALL_REQUEST_TYPES}

BY_CLASS: Dict[int, List[RequestType]] = {
    3: [rt for rt in ALL_REQUEST_TYPES if rt.priority_class == 3],
    2: [rt for rt in ALL_REQUEST_TYPES if rt.priority_class == 2],
    1: [rt for rt in ALL_REQUEST_TYPES if rt.priority_class == 1],
}

# Probability weights for random class selection
# Emergency rarely generated; Normal most frequent — matches real traffic
CLASS_WEIGHTS: Dict[int, float] = {3: 0.10, 2: 0.30, 1: 0.60}


# ── Helpers ───────────────────────────────────────────────────────────

def sample_request_type(priority_class: int, rng: np.random.Generator) -> RequestType:
    """Pick a random RequestType from the given priority class."""
    options = BY_CLASS[priority_class]
    return options[rng.integers(len(options))]


def sample_random_request_type(rng: np.random.Generator) -> RequestType:
    """Pick a random RequestType across all classes using CLASS_WEIGHTS."""
    classes = [3, 2, 1]
    weights = [CLASS_WEIGHTS[c] for c in classes]
    chosen_class = rng.choice(classes, p=weights)
    return sample_request_type(int(chosen_class), rng)


def summary_table() -> str:
    """Return a formatted table of all request types for inspection."""
    lines = [
        f"{'Name':<30} {'Class':<7} {'CPU':>6} {'Data(MB)':>9} "
        f"{'DL(ms)':>8} {'BW(Mbps)':>9} {'VNFs':>5}",
        '-' * 78,
    ]
    for cls in [3, 2, 1]:
        label = {3: 'Emergency', 2: 'Safety-Critical', 1: 'Normal'}[cls]
        lines.append(f'  [{label}]')
        for rt in BY_CLASS[cls]:
            lines.append(
                f"  {rt.name:<28} {rt.priority_class:>5}  "
                f"{rt.cpu_units:>6.1f} {rt.data_size_mb:>9.1f} "
                f"{rt.deadline_ms:>8.0f} {rt.bandwidth_mbps:>9.1f} "
                f"{rt.vnf_chain_len:>5}"
            )
    return '\n'.join(lines)


if __name__ == '__main__':
    print(summary_table())
