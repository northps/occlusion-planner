"""Render a traffic snapshot through a camera and measure what each vehicle shows.

Vehicles are boxes drawn far-to-near (painter's algorithm) into an id buffer, then static
occluders (poles, trees, signs: polygons in image pixels) go on top. For every vehicle we
count the pixels it would cover alone and the pixels it still owns in the buffer.
"""

import cv2
import numpy as np

OCCLUDER = -1


def _near_distance(v, cam):
    """Horizontal distance from the camera to the closest point of the vehicle footprint."""
    dx = max(abs(cam.x - v.x) - v.w / 2, 0.0)
    dy = max(abs(cam.y - v.y) - v.l / 2, 0.0)
    return np.hypot(dx, dy)


def render(cam, vehicles, occluders=(), scale=0.5):
    """Returns the id buffer (at `scale`) and per-vehicle hull info {vid: (hull, total_px, in_frame_px)}."""
    w, h = int(round(cam.width * scale)), int(round(cam.height_px * scale))
    buf = np.zeros((h, w), np.int32)
    frame = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    hulls = {}
    for v in sorted(vehicles, key=lambda v: -_near_distance(v, cam)):
        uv, z = cam.project(v.corners())
        if (z <= 0.5).any():
            continue
        hull = cv2.convexHull((uv * scale).astype(np.float32))
        total = cv2.contourArea(hull)
        if total <= 0:
            continue
        inside, _ = cv2.intersectConvexConvex(frame, hull)
        if inside <= 0:
            continue
        cv2.fillConvexPoly(buf, np.round(hull).astype(np.int32), int(v.vid))
        hulls[v.vid] = (hull, total, inside)
    for poly in occluders:
        cv2.fillPoly(buf, [np.round(np.asarray(poly, float) * scale).astype(np.int32)], OCCLUDER)
    return buf, hulls


def measure(cam, vehicles, y_zone, occluders=(), scale=0.5, min_frame_frac=0.9, min_px=60.0,
            min_axle_gap_px=3.0):
    """Visibility records for the vehicles whose centre lies in the counting zone y_zone=(lo, hi).

    A record has: kind, lane, y, total_px (full-res pixels the vehicle covers when alone),
    visible (fraction of those still seen), axles_seen (fraction of camera-side wheels seen),
    axles_resolved (whether neighbouring axles are at least min_axle_gap_px apart).
    Vehicles mostly outside the frame are skipped; ones smaller than min_px are kept and flagged.
    """
    buf, hulls = render(cam, vehicles, occluders, scale)
    counts = np.bincount((buf.ravel() + 1), minlength=1)  # +1 so OCCLUDER lands in bin 0
    s2 = scale * scale
    h, w = buf.shape
    out = []
    for v in vehicles:
        if not (y_zone[0] <= v.y <= y_zone[1]) or v.vid not in hulls:
            continue
        hull, total, inside = hulls[v.vid]
        if inside / total < min_frame_frac:
            continue
        seen = counts[v.vid + 1] if v.vid + 1 < len(counts) else 0
        wheels, _ = cam.project(v.wheel_points(cam.x))
        px = np.round(wheels * scale).astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        hit = np.zeros(len(px), bool)
        hit[ok] = buf[px[ok, 1], px[ok, 0]] == v.vid
        gaps = np.linalg.norm(np.diff(wheels, axis=0), axis=1)
        out.append(dict(kind=v.kind, lane=v.lane, y=v.y, total_px=total / s2, visible=seen / inside,
                        axles_seen=float(hit.mean()), axles_resolved=bool(gaps.min() >= min_axle_gap_px),
                        too_small=total / s2 < min_px))
    return out
