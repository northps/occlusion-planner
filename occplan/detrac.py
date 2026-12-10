"""UA-DETRAC annotations, and the same box-overlap occlusion measure for simulated traffic.

DETRAC marks occlusion as the overlap between a vehicle's box and the boxes around it
(<region_overlap>), so its "occlusion ratio" is a 2-D box measure, not a pixel one. Each
region has an occlusion_status: 0 = this vehicle is hidden by the other (annotated) vehicle,
1 = this vehicle is the one in front, -1 = hidden by something not annotated (a hedge, a
pole, a vehicle in an ignored region). Checked by drawing examples.

Annotators did not always mark both sides of a pair: in some sequences the hidden vehicle
carries the region (status 0), in others only the vehicle in front does (status 1). So
`frame_occlusion` collects both sides before measuring. To compare like with like, `box_occlusion` computes that measure on simulated vehicles
from the boxes their 3-D models project to.

UA-DETRAC: L. Wen, D. Du, Z. Cai et al., "UA-DETRAC: A New Benchmark and Protocol for
Multi-Object Detection and Tracking", CVIU 2020.
"""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares

from .traffic import Vehicle
from .vehicles import VEHICLES

# DETRAC vehicle_type -> our closest box model.
KIND = {"car": "car", "van": "van", "bus": "bus", "others": "truck6"}


def _box(e):
    return tuple(float(e.get(k)) for k in ("left", "top", "width", "height"))


def parse(xml):
    """{'ignored': [box], 'frames': {num: [target]}}; a box is (left, top, width, height)."""
    root = ET.fromstring(xml)
    ignored = []
    ign = root.find("ignored_region")
    if ign is not None:
        ignored = [_box(b) for b in ign.findall("box")]
    frames = {}
    for fr in root.findall("frame"):
        ts = []
        for t in fr.find("target_list").findall("target"):
            a = t.find("attribute")
            occ = t.find("occlusion")
            regions = []
            if occ is not None:
                regions = [_box(r) + (int(r.get("occlusion_status", 1)), int(r.get("occlusion_id", -1)))
                           for r in occ.findall("region_overlap")]
            ts.append(dict(id=int(t.get("id")), box=_box(t.find("box")), type=a.get("vehicle_type"),
                           trunc=float(a.get("truncation_ratio", 0)), regions=regions))
        frames[int(fr.get("num"))] = ts
    return dict(ignored=ignored, frames=frames)


def covered_fraction(box, rects):
    """Fraction of `box` covered by the union of `rects` (all (l, t, w, h)), on a 0.5 px grid."""
    l, t, w, h = box
    if w <= 0 or h <= 0 or not rects:
        return 0.0
    step = 0.5
    nx, ny = max(int(np.ceil(w / step)), 1), max(int(np.ceil(h / step)), 1)
    m = np.zeros((ny, nx), bool)
    for rl, rt, rw, rh in rects:
        x0, x1 = int(np.floor((rl - l) / step)), int(np.ceil((rl + rw - l) / step))
        y0, y1 = int(np.floor((rt - t) / step)), int(np.ceil((rt + rh - t) / step))
        m[max(y0, 0):max(min(y1, ny), 0), max(x0, 0):max(min(x1, nx), 0)] = True
    return float(m.mean())


BY_VEHICLE, IN_FRONT, BY_OTHER = 0, 1, -1


def annotated_occlusion(target, statuses=(BY_VEHICLE,)):
    """Share of one target's box covered by its own overlap regions whose status is in `statuses`.
    For occlusion by vehicles use frame_occlusion, which also reads the other side of each pair."""
    return covered_fraction(target["box"], [r[:4] for r in target["regions"] if r[4] in statuses])


def frame_occlusion(targets):
    """{target id: share of its box hidden by other annotated vehicles}, from both sides of each
    pair: a status-0 region on A hides A; a status-1 region on A hides the vehicle it names."""
    hidden = {t["id"]: [] for t in targets}
    for t in targets:
        for r in t["regions"]:
            if r[4] == BY_VEHICLE:
                hidden[t["id"]].append(r[:4])
            elif r[4] == IN_FRONT and r[5] in hidden:
                hidden[r[5]].append(r[:4])
    return {t["id"]: covered_fraction(t["box"], hidden[t["id"]]) for t in targets}


def overlap(a, b):
    """Area of a ∩ b over the area of a."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max(a[2] * a[3], 1e-9)


def in_ignored(box, regions, frac=0.5):
    return any(overlap(box, r) > frac for r in regions)


def projected_box(cam, v):
    """Image box (l, t, w, h) of a vehicle's 3-D box, and whether it lies fully in the frame."""
    uv, z = cam.project(v.corners())
    if (z <= 0.5).any():
        return None, False
    lo, hi = uv.min(0), uv.max(0)
    inside = lo[0] >= 0 and lo[1] >= 0 and hi[0] <= cam.width and hi[1] <= cam.height_px
    return (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]), inside


def box_occlusion(cam, vehicles):
    """{vid: DETRAC-style occlusion}: box covered by boxes of vehicles nearer the camera.

    "Nearer" is by ground distance to the footprint, as in the renderer; DETRAC's annotators
    marked the vehicle in front as the occluder, which is the same thing on a straight road.
    """
    boxes = {}
    for v in vehicles:
        b, _ = projected_box(cam, v)
        if b is not None:
            boxes[v.vid] = (b, np.hypot(max(abs(cam.x - v.x) - v.w / 2, 0), max(abs(cam.y - v.y) - v.l / 2, 0)))
    out = {}
    for vid, (b, d) in boxes.items():
        rects = []
        for o, (ob, od) in boxes.items():
            if o != vid and od < d and overlap(b, ob) > 0:
                l, t = max(b[0], ob[0]), max(b[1], ob[1])
                r, btm = min(b[0] + b[2], ob[0] + ob[2]), min(b[1] + b[3], ob[1] + ob[3])
                rects.append((l, t, r - l, btm - t))
        out[vid] = covered_fraction(b, rects)
    return out


def place(cam, box, kind, heading=1.0):
    """Ground position (X, Y) of a vehicle whose 3-D box best explains an annotated 2-D box.

    Fits the left, right and bottom edges (the top depends on the vehicle's height, which
    we only know by class); returns (X, Y, fitted_box, iou).
    """
    spec = VEHICLES[kind]
    l, t, w, h = box
    g = cam.ground_point([[l + w / 2, t + h]])[0]
    if not np.isfinite(g).all() or g[1] <= 0:
        return None
    y0 = g[1] + spec["l"] / 2

    def model(p):
        v = Vehicle(0, kind, 0, p[0], p[1], spec)
        b, _ = projected_box(cam, v)
        return b

    def res(p):
        b = model(p)
        if b is None:
            return np.full(3, 1e3)
        return np.array([b[0] - l, b[0] + b[2] - (l + w), b[1] + b[3] - (t + h)])

    sol = least_squares(res, [g[0], y0], x_scale=[1.0, 5.0], max_nfev=60)
    b = model(sol.x)
    if b is None:
        return None
    return float(sol.x[0]), float(sol.x[1]), b, iou(b, box)


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)
