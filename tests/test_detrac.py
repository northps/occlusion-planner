import unittest

import numpy as np

from occplan import detrac
from occplan.camera import Camera
from occplan.traffic import Vehicle
from occplan.vehicles import VEHICLES

XML = b"""<?xml version="1.0"?>
<sequence name="T">
 <ignored_region><box left="0" top="0" width="50" height="40"/></ignored_region>
 <frame density="2" num="1"><target_list>
  <target id="1"><box left="100" top="100" width="40" height="20"/>
   <attribute orientation="0" speed="1" trajectory_length="3" truncation_ratio="0" vehicle_type="car"/>
   <occlusion>
    <region_overlap left="100" top="100" width="20" height="20" occlusion_id="2" occlusion_status="0"/>
    <region_overlap left="110" top="100" width="20" height="10" occlusion_id="3" occlusion_status="0"/>
    <region_overlap left="130" top="110" width="10" height="10" occlusion_id="4" occlusion_status="1"/>
   </occlusion></target>
  <target id="2"><box left="10" top="10" width="20" height="20"/>
   <attribute orientation="0" speed="1" trajectory_length="3" truncation_ratio="0.2" vehicle_type="others"/></target>
 </target_list></frame>
</sequence>"""


def cam():
    return Camera(focal=1200, cx=480, cy=270, width=960, height_px=540, yaw=np.radians(5),
                  pitch=np.radians(12), roll=0.0, height=9.0)


class Annotations(unittest.TestCase):
    def test_parse_and_ratio(self):
        a = detrac.parse(XML)
        t1, t2 = a["frames"][1]
        # union of a 20x20 and a 20x10 overlapping by 10x10 -> 500 of 800 px; the status-1
        # region is where this car hides another one and does not count
        self.assertAlmostEqual(detrac.annotated_occlusion(t1), 500 / 800, places=2)
        self.assertAlmostEqual(detrac.annotated_occlusion(t1, (0, 1)), 600 / 800, places=2)
        self.assertEqual(detrac.KIND[t2["type"]], "truck6")
        self.assertTrue(detrac.in_ignored(t2["box"], a["ignored"]))
        self.assertFalse(detrac.in_ignored(t1["box"], a["ignored"]))

    def test_frame_occlusion_reads_both_sides(self):
        front = dict(id=1, box=(0, 0, 10, 10), regions=[(5, 0, 5, 10, 1, 2)])  # 1 hides half of 2
        back = dict(id=2, box=(5, 0, 10, 10), regions=[])                     # 2 did not mark it
        occ = detrac.frame_occlusion([front, back])
        self.assertEqual(occ[1], 0.0)
        self.assertAlmostEqual(occ[2], 0.5, places=2)


class Geometry(unittest.TestCase):
    def test_place_recovers_position(self):
        c = cam()
        for kind, x, y in (("car", 1.5, 35.0), ("bus", -2.0, 50.0), ("truck6", 4.0, 28.0)):
            v = Vehicle(1, kind, 0, x, y, VEHICLES[kind])
            box, inside = detrac.projected_box(c, v)
            self.assertTrue(inside)
            px, py, _, iou = detrac.place(c, box, kind)
            self.assertAlmostEqual(px, x, delta=0.05)
            self.assertAlmostEqual(py, y, delta=0.2)
            self.assertGreater(iou, 0.98)

    def test_box_occlusion_front_hides_back(self):
        c = cam()
        bus = Vehicle(1, "bus", 0, 0.0, 30.0, VEHICLES["bus"])
        car = Vehicle(2, "car", 0, 0.0, 44.0, VEHICLES["car"])
        far = Vehicle(3, "car", 0, 12.0, 44.0, VEHICLES["car"])
        occ = detrac.box_occlusion(c, [bus, car, far])
        self.assertEqual(occ[1], 0.0)
        self.assertGreater(occ[2], 0.5)
        self.assertEqual(occ[3], 0.0)


class CarCalibrationTest(unittest.TestCase):
    def test_recovers_camera_from_car_tracks(self):
        from occplan.carcal import _boxes, calibrate_from_cars
        truth = Camera(900, 480, 270, 960, 540, np.radians(-25), np.radians(18), np.radians(1), 9.0)
        rng = np.random.RandomState(1)
        tracks = []
        for _ in range(40):
            car = VEHICLES["car"]
            spec = dict(l=car["l"] * rng.uniform(0.9, 1.1), w=car["w"] * rng.uniform(0.93, 1.07),
                        h=car["h"] * rng.uniform(0.9, 1.15))  # real cars are not all the same size
            x = rng.uniform(-8, 8)
            t = np.arange(0, 80, 10)
            y = rng.uniform(20, 60) + rng.uniform(0.3, 0.8) * rng.choice([-1, 1]) * t
            y = y + rng.normal(0, 0.05, len(t)).cumsum()
            b = _boxes(truth, np.full(len(t), x), y, spec) + rng.normal(0, 1, (len(t), 4))
            ok = (b[:, 0] > 0) & (b[:, 2] < 960) & (b[:, 3] < 540) & (y > 8)
            tracks.append([(f, (x0, y0, x1 - x0, y1 - y0)) for f, (x0, y0, x1, y1) in zip(t[ok], b[ok])])
        cam = calibrate_from_cars(tracks, 960, 540).camera
        self.assertAlmostEqual(cam.height, 9.0, delta=0.9)
        self.assertAlmostEqual(cam.focal, 900, delta=110)
        self.assertAlmostEqual(np.degrees(cam.pitch), 18, delta=3)


if __name__ == "__main__":
    unittest.main()
