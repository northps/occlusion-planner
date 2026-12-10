"""Round trip: draw lane markings from a known camera, calibrate from the picture, compare.

Run: python -m unittest discover tests
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from occplan.calibrate import calibrate  # noqa: E402
from occplan.camera import Camera  # noqa: E402
from occplan.occlusion import measure  # noqa: E402
from occplan.synthetic import road  # noqa: E402
from occplan.traffic import Vehicle  # noqa: E402
from occplan.vehicles import VEHICLES  # noqa: E402


def truth():
    return Camera(1500, 800, 450, 1600, 900, np.radians(14), np.radians(9), np.radians(-1.0), 11.0)


LINES = [("solid", 6.0), ("dashed", 9.6), ("dashed", 13.2), ("dashed", 16.8), ("solid", 20.4)]


class RoundTrip(unittest.TestCase):
    def test_recovers_camera(self):
        cam = truth()
        img = road(cam, LINES, dash_period=12.0, dash_length=3.0, phase=1.3)
        # Polygon over the carriageway between 28 m and 110 m.
        corners = np.array([[5.6, 28, 0], [20.8, 28, 0], [20.8, 110, 0], [5.6, 110, 0]])
        roi = np.clip(cam.project(corners)[0], 0, [1599, 899])
        cal = calibrate(img, roi, lane_width=3.6)
        got = cal.camera
        self.assertLess(cal.rms, 1.0)
        self.assertAlmostEqual(got.height, cam.height, delta=0.03 * cam.height)
        self.assertAlmostEqual(got.focal, cam.focal, delta=0.03 * cam.focal)
        self.assertAlmostEqual(np.degrees(got.pitch), np.degrees(cam.pitch), delta=0.3)
        self.assertAlmostEqual(cal.period, 12.0, delta=0.4)
        self.assertAlmostEqual(cal.dash, 3.0, delta=0.3)


class Occlusion(unittest.TestCase):
    def test_truck_hides_car_behind_it(self):
        cam = truth()
        truck = Vehicle(1, "semi", 0, 9.6, 50.0, VEHICLES["semi"])
        # A car just beyond the truck on the far side of it from the camera.
        car = Vehicle(2, "car", 1, 11.4, 58.0, VEHICLES["car"])
        recs = {r["kind"]: r for r in measure(cam, [truck, car], (0, 200))}
        self.assertGreater(recs["semi"]["visible"], 0.95)
        self.assertLess(recs["car"]["visible"], 0.5)

    def test_lone_vehicle_fully_visible(self):
        cam = truth()
        car = Vehicle(1, "car", 0, 9.6, 50.0, VEHICLES["car"])
        (r,) = measure(cam, [car], (0, 200))
        self.assertGreater(r["visible"], 0.97)
        self.assertEqual(r["axles_seen"], 1.0)


if __name__ == "__main__":
    unittest.main()
