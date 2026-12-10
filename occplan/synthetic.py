"""Draw a road and traffic from a camera model alone, with no footage.

Used for the round-trip test (draw markings from a known camera, calibrate, compare) and for
pictures that can be published when the real footage cannot.
"""

import cv2
import numpy as np

from .occlusion import _near_distance


def _quad(cam, x0, x1, y0, y1, scale=1.0):
    uv, z = cam.project(np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]))
    if (z <= 0.5).any():
        return None
    return np.round(uv * scale).astype(np.int32)


def road(cam, lines, dash_period=12.0, dash_length=3.0, y_range=(5.0, 400.0), mark_width=0.15,
         phase=0.0, sky=(205, 190, 175), ground=(95, 125, 105), asphalt=(92, 92, 96)):
    """lines: [(kind, x)] with kind 'solid' or 'dashed'. Returns a BGR image."""
    img = np.zeros((cam.height_px, cam.width, 3), np.uint8)
    img[:] = ground
    horizon = cam.project(np.array([[0.0, 1e5, 0.0]]))[0][0][1]
    img[:max(int(horizon), 0)] = sky
    xs = [x for _, x in lines]
    q = _quad(cam, min(xs) - 0.5, max(xs) + 0.5, y_range[0], y_range[1])
    if q is not None:
        cv2.fillConvexPoly(img, q, asphalt)
    for kind, x in lines:
        if kind == "solid":
            spans = [(y_range[0], y_range[1])]
        else:
            start = phase + np.ceil((y_range[0] - phase) / dash_period) * dash_period
            spans = [(y, y + dash_length) for y in np.arange(start, y_range[1], dash_period)]
        for y0, y1 in spans:
            q = _quad(cam, x - mark_width / 2, x + mark_width / 2, y0, y1)
            if q is not None:
                cv2.fillConvexPoly(img, q, (245, 245, 245), lineType=cv2.LINE_AA)
    return img


_FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
_PALETTE = {"car": (60, 60, 200), "pickup": (200, 200, 200), "pickup_cage": (90, 160, 210),
            "van": (230, 230, 230), "bus": (40, 140, 230), "truck6": (60, 150, 60), "truck10": (50, 110, 50),
            "semi": (40, 60, 140), "full_trailer": (120, 70, 40)}


def traffic(img, cam, vehicles):
    """Draw vehicles as shaded boxes, far to near."""
    out = img.copy()
    for v in sorted(vehicles, key=lambda v: -_near_distance(v, cam)):
        c = v.corners()
        uv, z = cam.project(c)
        if (z <= 0.5).any():
            continue
        base = np.array(_PALETTE.get(v.kind, (128, 128, 128)), float)
        faces = []
        for f in _FACES:
            centre = c[list(f)].mean(0)
            faces.append((np.linalg.norm(centre - cam.centre), f, centre))
        for _, f, centre in sorted(faces, key=lambda t: -t[0]):
            shade = 1.15 if centre[2] >= v.h - 1e-6 else (0.75 if abs(centre[0] - v.x) > 1e-6 else 0.95)
            colour = tuple(int(x) for x in np.clip(base * shade, 0, 255))
            pts = np.round(uv[list(f)]).astype(np.int32)
            cv2.fillConvexPoly(out, pts, colour, lineType=cv2.LINE_AA)
            cv2.polylines(out, [pts], True, (30, 30, 30), 1, cv2.LINE_AA)
    return out
