"""Monte Carlo occlusion statistics for one camera, plus what-if camera heights."""

import cv2
import numpy as np

from .occlusion import measure
from .traffic import DEFAULT_SCENARIOS, Scenario, snapshot
from .vehicles import HEAVY, MOTORWAY_MIX, VEHICLES


def lanes_from_lines(lines, lane_width, tol=0.35):
    """Lane centres from sorted line positions: neighbours about one lane width apart make a lane."""
    xs = sorted(x for _, x in lines)
    return [(a + b) / 2 for a, b in zip(xs[:-1], xs[1:]) if abs((b - a) - lane_width) <= tol * lane_width]


def simulate(cam, lane_x, y_zone, scenario, n, mix=None, heavy_lane_weight=(2.0, 1.2, 0.6, 0.2),
             occluders=(), seed=0):
    rng = np.random.RandomState(seed)
    records = []
    for _ in range(n):
        vs = snapshot(rng, lane_x, y_zone, scenario, mix or MOTORWAY_MIX, heavy_lane_weight)
        records.extend(measure(cam, vs, y_zone, occluders))
    for r in records:
        r["visible"] = min(r["visible"], 1.0)
    return records


def summarise(records, n_lanes, hidden_at=0.5):
    """Share of vehicles more than half hidden, by lane and by light/heavy, plus axle visibility."""

    def stats(rs):
        if not rs:
            return None
        vis = np.array([r["visible"] for r in rs])
        return dict(n=len(rs), mean_visible=float(vis.mean()), hidden=float((vis < hidden_at).mean()),
                    fully_seen=float((vis > 0.95).mean()))

    out = dict(all=stats(records), lanes=[], kinds={})
    for lane in range(n_lanes):
        rs = [r for r in records if r["lane"] == lane]
        out["lanes"].append(dict(all=stats(rs),
                                 light=stats([r for r in rs if r["kind"] not in HEAVY]),
                                 heavy=stats([r for r in rs if r["kind"] in HEAVY])))
    for kind in VEHICLES:
        rs = [r for r in records if r["kind"] == kind]
        if rs:
            s = stats(rs)
            s["axles_all_seen"] = float(np.mean([r["axles_seen"] == 1.0 and r["axles_resolved"] for r in rs]))
            out["kinds"][kind] = s
    heavy = [r for r in records if r["kind"] in HEAVY]
    out["heavy_axles_all_seen"] = float(np.mean([r["axles_seen"] == 1.0 and r["axles_resolved"]
                                                 for r in heavy])) if heavy else None
    out["too_small"] = float(np.mean([r["too_small"] for r in records])) if records else None
    return out


def heatmap(img, cam, lane_x, lane_width, y_zone, records, bin_m=5.0, alpha=0.55, with_legend=True):
    """Colour each lane x distance cell by the share of vehicles there that were more than half hidden."""
    out = img.copy()
    over = img.copy()
    ys = np.arange(y_zone[0], y_zone[1], bin_m)
    for lane, x in enumerate(lane_x):
        for y in ys:
            rs = [r for r in records if r["lane"] == lane and y <= r["y"] < y + bin_m]
            if len(rs) < 5:
                continue
            hidden = np.mean([r["visible"] < 0.5 for r in rs])
            quad = np.array([[x - lane_width / 2, y, 0], [x + lane_width / 2, y, 0],
                             [x + lane_width / 2, y + bin_m, 0], [x - lane_width / 2, y + bin_m, 0]])
            uv, z = cam.project(quad)
            if (z <= 0).any():
                continue
            colour = cv2.applyColorMap(np.uint8([[int(np.clip(hidden / 0.6, 0, 1) * 255)]]),
                                       cv2.COLORMAP_TURBO)[0, 0].tolist()
            cv2.fillConvexPoly(over, np.round(uv).astype(np.int32), colour)
    cv2.addWeighted(over, alpha, out, 1 - alpha, 0, out)
    if with_legend:
        legend(out)
    return out


def legend(img):
    h = img.shape[0]
    x0, y0, w, hh = 20, h - 60, 220, 14
    bar = cv2.applyColorMap(np.tile(np.linspace(0, 255, w).astype(np.uint8), (hh, 1)), cv2.COLORMAP_TURBO)
    img[y0:y0 + hh, x0:x0 + w] = bar
    for frac, text in ((0, "0%"), (0.5, "30%"), (1, ">=60%")):
        cv2.putText(img, text, (x0 + int(frac * (w - 30)), y0 + hh + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "share of vehicles >50% hidden", (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)


def scenarios_from(cfg):
    if not cfg:
        return DEFAULT_SCENARIOS
    return [Scenario(s["name"], s["density"], s.get("min_gap", 2.0), s.get("label")) for s in cfg]
