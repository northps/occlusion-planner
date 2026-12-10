"""Calibrate a road camera from its own lane markings.

Inputs: an empty-road image (a median of frames works well), a polygon around one carriageway,
and the lane width. Nothing else: no pole height, no lens spec, no dash length.

How:
1. Find the white marks inside the polygon and fit their common vanishing point.
2. Group marks into lane lines by their angle around the vanishing point.
3. Along each dashed line, 1 / (distance to the vanishing point) is affine in road distance,
   so dash starts are evenly spaced in that measure. That numbers the dashes, even with gaps.
4. Solve focal length, tilt, height, dash period and dash length together by least squares:
   the lane width sets the scale, the dash rhythm sets the along-road scale, and together they
   pin down the focal length.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera import Camera


class Mark:
    """One white mark: endpoints nearer to (p_near) and farther from (p_far) the camera."""

    def __init__(self, p_near, p_far, length, width, pixels):
        self.p_near, self.p_far = p_near, p_far
        self.length, self.width = length, width
        self.pixels = pixels


def find_marks(img, roi, min_area=20, v_min=185, s_max=45, solid_min_len=150, contrast=None):
    """White marks inside the polygon. Short marks cut by the polygon or the frame edge are dropped:
    their cut end would lie about where the dash ends.

    By default a mark is any pixel brighter than v_min. With `contrast`, it is any pixel at least
    that much brighter than the road around it (white top-hat), for dull or wet roads."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if contrast is None:
        bright = hsv[..., 2] >= v_min
    else:
        tophat = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
        bright = tophat >= contrast
    white = (bright & (hsv[..., 1] <= s_max)).astype(np.uint8)
    mask = np.zeros_like(white)
    cv2.fillPoly(mask, [np.asarray(roi, np.int32)], 1)
    white &= mask
    inner = cv2.erode(mask, np.ones((7, 7), np.uint8))
    inner[:3, :] = inner[-3:, :] = 0
    inner[:, :3] = inner[:, -3:] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(white)
    marks = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = np.c_[xs, ys].astype(float)
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        d = vt[0] if vt[0][1] >= 0 else -vt[0]
        t = (pts - c) @ d
        length = t.max() - t.min()
        width = len(pts) / max(length, 1.0)
        if length < 2.5 * width:  # blobs, arrows, squares
            continue
        if length < solid_min_len and not inner[ys, xs].all():
            continue
        # Ends of the centre line, not the outermost pixels: a dash's square-cut ends look slanted
        # in the image, so its corners overshoot the centre line's end.
        perp = (pts - c) @ np.array([-d[1], d[0]])
        centre = np.abs(perp) <= max(0.75, 0.25 * width)
        tc = t[centre] if centre.sum() >= 2 else t
        marks.append(Mark(c + d * tc.max(), c + d * tc.min(), length, width, pts))
    return marks


def _line(p, q):
    l = np.cross([p[0], p[1], 1.0], [q[0], q[1], 1.0])
    return l / np.hypot(l[0], l[1])


def vanishing_point(marks, iters=2000, tol_deg=1.5, seed=0):
    rng = np.random.RandomState(seed)
    lines = np.array([_line(m.p_near, m.p_far) for m in marks])
    w = np.array([m.length for m in marks])
    mids = np.array([(m.p_near + m.p_far) / 2 for m in marks])
    dirs = np.array([(m.p_far - m.p_near) / max(np.linalg.norm(m.p_far - m.p_near), 1e-6) for m in marks])

    def inliers(v):
        to_v = v[:2] - mids
        to_v /= np.linalg.norm(to_v, axis=1, keepdims=True) + 1e-9
        return (to_v * dirs).sum(1) > np.cos(np.radians(tol_deg))

    best, best_score = None, -1
    for _ in range(iters):
        i, j = rng.choice(len(marks), 2, replace=False)
        v = np.cross(lines[i], lines[j])
        if abs(v[2]) < 1e-9:
            continue
        v = v / v[2]
        score = w[inliers(v)].sum()
        if score > best_score:
            best, best_score = v, score
    keep = inliers(best)
    # Refine: least-squares point closest to all inlier lines, weighted by mark length.
    A = lines[keep, :2] * w[keep, None]
    b = -lines[keep, 2] * w[keep]
    v = np.linalg.lstsq(A, b, rcond=None)[0]
    return v, keep


def group_lines(marks, vp, gap_deg=0.6):
    """Group marks into lane lines, ordered left to right."""
    mids = np.array([(m.p_near + m.p_far) / 2 for m in marks])
    ang = np.degrees(np.arctan2(mids[:, 0] - vp[0], mids[:, 1] - vp[1]))  # 0 = straight down
    order = np.argsort(ang)  # left of the image first
    groups, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if ang[b] - ang[a] > gap_deg:
            groups.append(cur)
            cur = []
        cur.append(b)
    groups.append(cur)
    return [[marks[i] for i in g] for g in groups]


def number_dashes(dashes, vp):
    """Give each dash an integer index k along its line (missing dashes leave gaps)."""
    u_near = np.array([1.0 / np.linalg.norm(d.p_near - vp) for d in dashes])
    u_far = np.array([1.0 / np.linalg.norm(d.p_far - vp) for d in dashes])
    order = np.argsort(u_near)
    u_near, u_far = u_near[order], u_far[order]
    dashes = [dashes[i] for i in order]
    gaps = np.diff(u_near)
    step = np.min(gaps[gaps > 0.5 * np.median(gaps)])
    k = np.round((u_near - u_near[0]) / step).astype(int)
    step = np.polyfit(k, u_near, 1)[0] if len(set(k)) > 1 else step
    ratio = float(np.median((u_far - u_near) / step))  # dash length / dash period
    return dashes, k, ratio


class Calibration:
    def __init__(self, camera, lines, period, dash, rms, vp, details):
        self.camera, self.lines, self.period, self.dash = camera, lines, period, dash
        self.rms, self.vp, self.details = rms, vp, details


def calibrate(img, roi, lane_width, dash_period=None, dashes_aligned=True, solid_min_len=150, min_dashes=3,
              max_shift=2, mark_options=None):
    """Returns a Calibration.

    Dashed lines are taken as neighbouring lane lines, one lane width apart, left to right.
    Solid lines (road edges) get their own lateral position, since shoulders differ in width.

    Lane width alone leaves one degree of freedom open (focal length trades against how far the
    dashes of one lane line are shifted along the road against the next). Close it with either
    dashes_aligned (dashes of neighbouring lines start side by side, as on most Thai motorways)
    or a known dash_period in metres.

    mark_options go to find_marks, e.g. {"contrast": 15, "s_max": 80} for dull or wet roads.
    """
    if not dashes_aligned and dash_period is None:
        raise ValueError("give dash_period or set dashes_aligned: focal length is not observable otherwise")
    h_img, w_img = img.shape[:2]
    marks = find_marks(img, roi, solid_min_len=solid_min_len, **(mark_options or {}))
    vp, keep = vanishing_point(marks)
    marks = [m for m, ok in zip(marks, keep) if ok]
    groups = group_lines(marks, vp)

    lines = []
    for g in groups:
        if max(m.length for m in g) >= solid_min_len:
            lines.append(dict(kind="solid", marks=g))
        elif len(g) >= min_dashes:
            dashes, k, ratio = number_dashes(g, vp)
            lines.append(dict(kind="dashed", marks=dashes, k=k, ratio=ratio))
    dashed = [l for l in lines if l["kind"] == "dashed"]
    solid = [l for l in lines if l["kind"] == "solid"]
    if len(dashed) < 2:
        raise RuntimeError("need at least two dashed lane lines inside the polygon")
    nd, ns = len(dashed), len(solid)
    cx, cy = w_img / 2.0, h_img / 2.0
    n_dash_res = sum(4 * len(l["marks"]) for l in dashed)

    def model(p, shifts):
        f, yaw, pitch, roll, height, x0, period, dash = p[:8]
        if dash_period is not None:
            period = dash_period
        if dashes_aligned:
            phases = p[8] + np.asarray(shifts) * period
            solid_x = p[9:9 + ns]
        else:
            phases = p[8:8 + nd]
            solid_x = p[8 + nd:8 + nd + ns]
        return Camera(f, cx, cy, w_img, h_img, yaw, pitch, roll, height), x0, period, dash, phases, solid_x

    def residuals(p, shifts, use_solid=True):
        cam, x0, period, dash, phases, solid_x = model(p, shifts)
        res = []
        for j, line in enumerate(dashed):
            X = x0 + j * lane_width
            Y0 = phases[j] + line["k"] * period
            n = len(Y0)
            world = np.r_[np.c_[np.full(n, X), Y0, np.zeros(n)], np.c_[np.full(n, X), Y0 + dash, np.zeros(n)]]
            obs = np.r_[[m.p_near for m in line["marks"]], [m.p_far for m in line["marks"]]]
            uv, _ = cam.project(world)
            res.append((uv - obs).ravel())
        for X, line in zip(solid_x, solid if use_solid else []):
            a, _ = cam.project(np.array([[X, 10.0, 0], [X, 300.0, 0]]))
            l = _line(a[0], a[1])
            pts = np.vstack([m.pixels[::25] for m in line["marks"]])
            res.append(0.5 * (pts @ l[:2] + l[2]))  # half weight: many points, less informative
        return np.concatenate(res)

    # Each line numbers its dashes from its own nearest one, so aligned lines differ by a whole
    # number of periods. Try the combinations.
    if dashes_aligned:
        rng = range(-max_shift, max_shift + 1)
        combos = [(0,) + c for c in _product(rng, nd - 1)]
    else:
        combos = [None]

    # Search on the dashes only (cheap), then refine the best with the road edges too.
    best, best_shifts = None, None
    for f0 in (0.8, 1.6):
        p0 = _initial(f0 * w_img, cx, cy, w_img, h_img, vp, dashed, solid, lane_width)
        if p0 is None:
            continue
        for shifts in combos:
            q0 = p0
            if dashes_aligned:
                ph = p0[8:8 + nd] - np.asarray(shifts) * p0[6]
                q0 = np.r_[p0[:8], np.mean(ph), p0[8 + nd:]]
            r = least_squares(residuals, q0, args=(shifts, False), max_nfev=400)
            if r.x[4] > 0 and (best is None or r.cost < best.cost):
                best, best_shifts = r, shifts
    if best is None:
        raise RuntimeError("calibration failed")
    best = least_squares(residuals, best.x, args=(best_shifts, True), loss="soft_l1", f_scale=2.0,
                         max_nfev=2000)
    cam, x0, period, dash, phases, solid_x = model(best.x, best_shifts)
    res = residuals(best.x, best_shifts)
    rms = float(np.sqrt(np.mean(res[:n_dash_res] ** 2)))  # dash endpoint reprojection error, px
    out_lines = [("dashed", float(x0 + j * lane_width)) for j in range(nd)] + \
                [("solid", float(x)) for x in solid_x]
    out_lines.sort(key=lambda t: t[1])
    details = dict(n_marks=len(marks), dashes_per_line=[len(l["marks"]) for l in dashed],
                   shifts=list(best_shifts) if best_shifts else None)
    return Calibration(cam, out_lines, float(period), float(dash), rms, vp, details)


def _product(values, n):
    out = [()]
    for _ in range(n):
        out = [o + (v,) for o in out for v in values]
    return out


def _initial(f, cx, cy, w_img, h_img, vp, dashed, solid, lane_width):
    d = np.array([(vp[0] - cx) / f, (vp[1] - cy) / f, 1.0])
    d /= np.linalg.norm(d)
    yaw = -np.arcsin(np.clip(d[0], -1, 1))
    pitch = np.arctan2(-d[1], d[2])
    cam = Camera(f, cx, cy, w_img, h_img, yaw, pitch, 0.0, 10.0)

    def ground_x(line):
        return np.nanmedian(cam.ground_point(np.array([m.p_near for m in line["marks"]]))[:, 0])

    xs = np.array([ground_x(l) for l in dashed])
    if np.any(np.isnan(xs)) or np.median(np.diff(xs)) <= 0:
        return None
    scale = lane_width / np.median(np.diff(xs))
    cam.height = 10.0 * scale
    periods, phases, dashes = [], [], []
    for line in dashed:
        g = cam.ground_point(np.array([m.p_near for m in line["marks"]]))
        k = line["k"]
        P, ph = np.polyfit(k, g[:, 1], 1) if len(set(k)) > 1 else (12.0, g[0, 1])
        periods.append(P)
        phases.append(ph)
        dashes.append(line["ratio"] * P)
    solid_x = [ground_x(l) for l in solid]
    return np.r_[f, yaw, pitch, 0.0, cam.height, xs[0] * scale, np.median(periods), np.median(dashes),
                 phases, solid_x]


def draw(img, cal, roi=None, step=10.0, far=150.0):
    """Overlay: lane lines and a 10 m grid re-projected from the solved camera."""
    out = img.copy()
    cam = cal.camera
    if roi is not None:
        cv2.polylines(out, [np.asarray(roi, np.int32)], True, (255, 200, 0), 1)
    xs = [x for _, x in cal.lines]
    ys = np.arange(0, far + 1e-6, 1.0)
    for x in xs:
        uv, z = cam.project(np.c_[np.full(len(ys), x), ys, np.zeros(len(ys))])
        uv = uv[z > 0.5].astype(int)
        cv2.polylines(out, [uv.reshape(-1, 1, 2)], False, (0, 0, 255), 2)
    for y in np.arange(step, far + 1e-6, step):
        uv, z = cam.project(np.array([[min(xs), y, 0], [max(xs), y, 0]]))
        if (z > 0.5).all():
            a, b = uv.astype(int)
            cv2.line(out, tuple(a), tuple(b), (0, 255, 0), 1)
            cv2.putText(out, "%dm" % y, (int(b[0]) + 4, int(b[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (0, 255, 0), 1)
    return out
