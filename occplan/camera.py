"""Pinhole camera over a flat road.

World frame (metres):
    X  across the road, increasing to the right as the camera sees it
    Y  along the road, increasing away from the camera
    Z  up, road surface at Z = 0
A calibrated camera stands at (0, 0, height); what-if cameras may stand elsewhere.
Lens distortion is ignored.
"""

import json

import numpy as np

# Camera axes (x right, y down, z forward) for a camera looking level along +Y.
_BASE = np.array([[1.0, 0.0, 0.0],
                  [0.0, 0.0, -1.0],
                  [0.0, 1.0, 0.0]])


def rotation(yaw, pitch, roll):
    """World-to-camera rotation. Radians: yaw turns right, pitch tilts down, roll turns clockwise."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    r_yaw = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])        # about world Z
    r_pitch = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])      # about camera x
    r_roll = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])       # about camera z
    return r_roll @ r_pitch @ _BASE @ r_yaw


class Camera:
    def __init__(self, focal, cx, cy, width, height_px, yaw, pitch, roll, height, x=0.0, y=0.0):
        self.focal = float(focal)
        self.cx, self.cy = float(cx), float(cy)
        self.width, self.height_px = int(width), int(height_px)
        self.yaw, self.pitch, self.roll = float(yaw), float(pitch), float(roll)
        self.height = float(height)
        self.x, self.y = float(x), float(y)

    @property
    def R(self):
        return rotation(self.yaw, self.pitch, self.roll)

    @property
    def centre(self):
        return np.array([self.x, self.y, self.height])

    def project(self, pts):
        """World points (N, 3) to pixels (N, 2) and depth (N,). Depth <= 0 means behind the camera."""
        pc = (np.asarray(pts, float) - self.centre) @ self.R.T
        z = pc[:, 2]
        safe = np.where(z > 1e-6, z, 1e-6)
        uv = np.c_[self.focal * pc[:, 0] / safe + self.cx, self.focal * pc[:, 1] / safe + self.cy]
        return uv, z

    def ground_point(self, uv):
        """Pixels (N, 2) to points on the road (N, 3). Rays at or above the horizon give NaN."""
        uv = np.atleast_2d(np.asarray(uv, float))
        rays = np.c_[(uv[:, 0] - self.cx) / self.focal, (uv[:, 1] - self.cy) / self.focal, np.ones(len(uv))]
        d = rays @ self.R  # rays in world axes
        down = d[:, 2] < -1e-9
        t = np.full(len(uv), np.nan)
        t[down] = -self.height / d[down, 2]
        return self.centre + d * t[:, None]

    def aimed_at(self, target, height=None, x=None, y=None):
        """A copy at a new place and height that aims its optical axis at a road point."""
        cam = Camera(self.focal, self.cx, self.cy, self.width, self.height_px, 0, 0, self.roll,
                     self.height if height is None else height,
                     self.x if x is None else x, self.y if y is None else y)
        rel = np.asarray(target, float)[:2] - np.array([cam.x, cam.y])
        cam.yaw = np.arctan2(rel[0], rel[1])
        cam.pitch = np.arctan2(cam.height, np.hypot(rel[0], rel[1]))
        return cam

    def axis_target(self):
        """Where the optical axis meets the road (None if it points above the horizon)."""
        p = self.ground_point([[self.cx, self.cy]])[0]
        return None if np.isnan(p[0]) else p

    def fov_deg(self):
        return float(np.degrees(2 * np.arctan(self.width / 2 / self.focal)))

    def to_dict(self):
        return dict(focal=self.focal, cx=self.cx, cy=self.cy, width=self.width, height_px=self.height_px,
                    yaw_deg=float(np.degrees(self.yaw)), pitch_deg=float(np.degrees(self.pitch)),
                    roll_deg=float(np.degrees(self.roll)), height_m=self.height, x_m=self.x, y_m=self.y,
                    hfov_deg=self.fov_deg())

    @classmethod
    def from_dict(cls, d):
        return cls(d["focal"], d["cx"], d["cy"], d["width"], d["height_px"], np.radians(d["yaw_deg"]),
                   np.radians(d["pitch_deg"]), np.radians(d["roll_deg"]), d["height_m"],
                   d.get("x_m", 0.0), d.get("y_m", 0.0))

    def save(self, path, extra=None):
        d = self.to_dict()
        d.update(extra or {})
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
