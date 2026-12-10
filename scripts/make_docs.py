"""Pictures for the README, drawn from a camera model only (no footage).

Run: python scripts/make_docs.py
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from occplan.camera import Camera  # noqa: E402
from occplan.planner import heatmap, lanes_from_lines, legend, simulate  # noqa: E402
from occplan.synthetic import road, traffic  # noqa: E402
from occplan.traffic import DEFAULT_SCENARIOS, snapshot  # noqa: E402
from occplan.vehicles import MOTORWAY_MIX  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "docs")
LINES = [("solid", 6.0), ("dashed", 9.6), ("dashed", 13.2), ("dashed", 16.8), ("solid", 20.4)]
ZONE = (30.0, 120.0)


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(img, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    os.makedirs(OUT, exist_ok=True)
    base = Camera(1500, 800, 450, 1600, 900, np.radians(14), np.radians(9), np.radians(-1.0), 11.0)
    target = base.axis_target()
    lane_x = lanes_from_lines(LINES, 3.6)
    jam = [s for s in DEFAULT_SCENARIOS if s.name == "jam"][0]
    small = (800, 450)

    tiles = []
    for h in (8.0, 16.0):
        cam = base.aimed_at(target, height=h)
        rng = np.random.RandomState(7)
        vs = snapshot(rng, lane_x, ZONE, jam, MOTORWAY_MIX)
        scene = traffic(road(cam, LINES, phase=1.3), cam, vs)
        recs = simulate(cam, lane_x, ZONE, jam, 120, seed=1)
        hidden = np.mean([r["visible"] < 0.5 for r in recs])
        heat = cv2.resize(heatmap(road(cam, LINES, phase=1.3), cam, lane_x, 3.6, ZONE, recs, with_legend=False), small)
        legend(heat)
        tiles.append(np.hstack([label(cv2.resize(scene, small), "pole %g m: one jammed instant" % h),
                                label(heat, "pole %g m: %d%% of vehicles >50%% hidden"
                                      % (h, round(100 * hidden)))]))
    cv2.imwrite(os.path.join(OUT, "what_if_height.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote docs/what_if_height.jpg")


if __name__ == "__main__":
    main()
