"""Camera calibration from the cars driving through it, for when the lane marks are too faint.

Every tracked car is a box of known typical size (4.6 x 1.8 x 1.5 m) that keeps its lateral
position and, over a few seconds, its speed. Solve one camera (focal, yaw, pitch, roll,
height) and, per track, a lateral position X, a start distance Y0 and a speed, so that the
projected 3-D boxes match the 2-D boxes. Constant speed means equal steps on the ground,
which pins the perspective much as lane dashes do; the car size fixes the scale; straight
tracks fix the road direction.

Single car sizes vary by +-10 %, so this is coarser than calibrating from lane marks; with
dozens of tracks the errors average out (see tests and the DETRAC check in the README).
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .camera import Camera
from .vehicles import VEHICLES


class CarCalibration:
    def __init__(self, camera, rms, n_tracks, n_boxes, iou):
        self.camera, self.rms, self.n_tracks, self.n_boxes, self.iou = camera, rms, n_tracks, n_boxes, iou


def _boxes(cam, X, Y, spec):
    """Projected bounding boxes (N, 4: left, top, right, bottom) of cars at (X[i], Y[i])."""
    n = len(X)
    dx = np.array([-1, 1]) * spec["w"] / 2
    dy = np.array([-1, 1]) * spec["l"] / 2
    corners = np.array([[a, b, c] for a in dx for b in dy for c in (0.0, spec["h"])])  # (8, 3)
    pts = np.repeat(np.c_[X, Y, np.zeros(n)], 8, axis=0) + np.tile(corners, (n, 1))
    uv, z = cam.project(pts)
    uv = uv.reshape(n, 8, 2)
    bad = (z.reshape(n, 8) <= 0.5).any(1)
    out = np.c_[uv[..., 0].min(1), uv[..., 1].min(1), uv[..., 0].max(1), uv[..., 1].max(1)]
    out[bad] = 1e4
    return out


def calibrate_from_cars(tracks, width, height_px, kind="car", max_tracks=80, per_track=6, seed=0):
    """tracks: list of lists of (time, box), box = (left, top, width, height), one list per car.

    Time is in any unit (frames). Use complete, unoccluded boxes only. Returns a CarCalibration.
    """
    rng = np.random.RandomState(seed)
    tracks = [t for t in tracks if len(t) >= 3]
    if len(tracks) > max_tracks:
        tracks = [tracks[i] for i in sorted(rng.choice(len(tracks), max_tracks, replace=False))]
    obs, tid, tt = [], [], []
    for k, t in enumerate(tracks):
        t = sorted(t, key=lambda e: e[0])
        idx = np.unique(np.linspace(0, len(t) - 1, min(per_track, len(t))).round().astype(int))
        for i in idx:
            l, tp, w, h = t[i][1]
            obs.append([l, tp, l + w, tp + h])
            tid.append(k)
            tt.append(t[i][0] - t[0][0])
    if len(tracks) < 5:
        raise RuntimeError("need at least 5 car tracks")
    obs, tid, tt = np.array(obs, float), np.array(tid), np.array(tt, float)
    nt, no = len(tracks), len(obs)
    spec = VEHICLES[kind]
    cx, cy = width / 2.0, height_px / 2.0

    def unpack(p):
        cam = Camera(p[0], cx, cy, width, height_px, p[1], p[2], p[3], p[4])
        X, Y0, v = p[5:5 + nt], p[5 + nt:5 + 2 * nt], p[5 + 2 * nt:]
        return cam, X, Y0[tid] + v[tid] * tt

    def residuals(p):
        cam, X, Y = unpack(p)
        return (_boxes(cam, X[tid], Y, spec) - obs).ravel()

    sparsity = lil_matrix((4 * no, 5 + 3 * nt), dtype=int)
    for i in range(no):
        rows = slice(4 * i, 4 * i + 4)
        sparsity[rows, :5] = 1
        for j in range(3):
            sparsity[rows, 5 + j * nt + tid[i]] = 1

    def start(f, yaw, pitch):
        cam = Camera(f, cx, cy, width, height_px, yaw, pitch, 0.0, 8.0)
        bottom = np.c_[(obs[:, 0] + obs[:, 2]) / 2, obs[:, 3]]
        g = cam.ground_point(bottom)
        if not np.isfinite(g).all() or (g[:, 1] <= 1).any():
            return None
        Y = g[:, 1] + spec["l"] / 2
        X, Y0, v = np.zeros(nt), np.zeros(nt), np.zeros(nt)
        for k in range(nt):
            m = tid == k
            X[k] = np.median(g[m, 0])
            v[k], Y0[k] = np.polyfit(tt[m], Y[m], 1) if np.ptp(tt[m]) > 0 else (0.0, Y[m].mean())
        return np.r_[f, yaw, pitch, 0.0, 8.0, X, Y0, v]

    best = None
    for f in (0.6, 0.9, 1.3, 2.0):
        for pitch in np.radians([8, 15, 25, 35]):
            for yaw in np.radians([-40, -20, 0, 20, 40]):
                p0 = start(f * width, yaw, pitch)
                if p0 is None:
                    continue
                r = least_squares(residuals, p0, jac_sparsity=sparsity, max_nfev=60, x_scale="jac")
                if r.x[4] > 0 and r.x[0] > 0 and (best is None or r.cost < best.cost):
                    best = r
    if best is None:
        raise RuntimeError("car calibration found no start in front of the camera")
    best = least_squares(residuals, best.x, jac_sparsity=sparsity, loss="soft_l1", f_scale=3.0,
                         max_nfev=500, x_scale="jac")
    cam, X, Y = unpack(best.x)
    res = residuals(best.x).reshape(-1, 4)
    fit = _boxes(cam, X[tid], Y, spec)
    inter = np.clip(np.minimum(fit[:, 2:], obs[:, 2:]) - np.maximum(fit[:, :2], obs[:, :2]), 0, None).prod(1)
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])  # noqa: E731
    iou = inter / (area(fit) + area(obs) - inter)
    return CarCalibration(cam, float(np.sqrt(np.median(res ** 2))), nt, no, float(np.median(iou)))
