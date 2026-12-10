"""Random traffic snapshots on straight lanes.

A snapshot is a list of vehicles parked where they would be at one instant. Gaps between
vehicles in a lane follow the scenario's density; heavy vehicles prefer the slow lanes
(the left lanes in Thailand), set by heavy_lane_weight.
"""

import numpy as np

from .vehicles import HEAVY, VEHICLES


class Vehicle:
    __slots__ = ("vid", "kind", "lane", "x", "y", "l", "w", "h", "axles")

    def __init__(self, vid, kind, lane, x, y, spec):
        self.vid, self.kind, self.lane = vid, kind, lane
        self.x, self.y = x, y  # centre of the footprint, metres
        self.l, self.w, self.h = spec["l"], spec["w"], spec["h"]
        self.axles = spec["axles"]

    def corners(self):
        """8 box corners (world). The vehicle points along +Y; its front is at larger Y."""
        x0, x1 = self.x - self.w / 2, self.x + self.w / 2
        y0, y1 = self.y - self.l / 2, self.y + self.l / 2
        return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (0.0, self.h)])

    def wheel_points(self, side_x):
        """One point per axle on the side facing the camera, at wheel-hub height."""
        x = self.x - self.w / 2 if side_x < self.x else self.x + self.w / 2
        front = self.y + self.l / 2
        return np.array([[x, front - a, 0.45] for a in self.axles])


class Scenario:
    def __init__(self, name, density, min_gap=2.0, label=None):
        self.name = name
        self.density = float(density)  # vehicles per km per lane
        self.min_gap = float(min_gap)  # bumper to bumper, metres
        self.label = label or name


DEFAULT_SCENARIOS = [
    Scenario("free", 18, min_gap=15.0, label="รถวิ่งคล่อง"),
    Scenario("dense", 45, min_gap=6.0, label="รถหนาแน่น"),
    Scenario("jam", 110, min_gap=1.5, label="รถติด"),
]


def lane_mixes(mix, n_lanes, heavy_lane_weight):
    """Per-lane class probabilities: heavy vehicles weighted toward the given lanes."""
    kinds = sorted(mix)
    base = np.array([mix[k] for k in kinds], float)
    weights = np.asarray(heavy_lane_weight, float)
    if len(weights) < n_lanes:
        weights = np.r_[weights, np.full(n_lanes - len(weights), weights[-1])]
    heavy = np.array([k in HEAVY for k in kinds])
    out = []
    for lane in range(n_lanes):
        p = base.copy()
        p[heavy] *= weights[lane] * n_lanes / weights[:n_lanes].sum()
        out.append(p / p.sum())
    return kinds, out


def snapshot(rng, lane_x, y_range, scenario, mix, heavy_lane_weight=(2.0, 1.2, 0.6, 0.2), sway=0.25,
             lane_mix=None, lane_density=None):
    """One instant of traffic. lane_x: centre X of each lane, left to right.

    When traffic has been measured, lane_mix (one {kind: share} per lane) and lane_density
    (vehicles per km, per lane) replace mix + heavy_lane_weight and scenario.density.
    sway is the sideways spread (sd, metres) of vehicles about the lane centre.
    """
    kinds, probs = lane_mixes(mix, len(lane_x), heavy_lane_weight)
    if lane_mix is not None:
        probs = [np.array([m.get(k, 0.0) for k in kinds], float) for m in lane_mix]
        probs = [p / p.sum() if p.sum() > 0 else np.full(len(kinds), 1.0 / len(kinds)) for p in probs]
    y_lo, y_hi = y_range
    vehicles, vid = [], 1
    for lane, x in enumerate(lane_x):
        density = lane_density[lane] if lane_density is not None else scenario.density
        if density <= 0:
            continue
        spacing = 1000.0 / density
        mean_len = sum(p * VEHICLES[k]["l"] for k, p in zip(kinds, probs[lane]))
        extra = max(spacing - mean_len - scenario.min_gap, 0.5)
        y = y_lo - 40.0 + rng.uniform(0, spacing)  # start behind the zone so it fills evenly
        while y < y_hi + 40.0:
            kind = kinds[rng.choice(len(kinds), p=probs[lane])]
            spec = VEHICLES[kind]
            cx = x + float(np.clip(rng.normal(0, sway), -2 * sway, 2 * sway))
            vehicles.append(Vehicle(vid, kind, lane, cx, y + spec["l"] / 2, spec))
            vid += 1
            y += spec["l"] + scenario.min_gap + rng.exponential(extra)
    return vehicles
