"""Command line.

    python -m occplan run SITE.yaml            calibrate (cached), simulate, write the report
    python -m occplan run SITE.yaml --recalibrate
"""

import argparse
import json
import os
import time

import cv2
import numpy as np
import yaml

from .calibrate import calibrate, draw
from .camera import Camera
from .planner import heatmap, lanes_from_lines, scenarios_from, simulate, summarise
from .vehicles import HEAVY


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    for key in ("image", "out_dir"):
        if key in cfg and not os.path.isabs(cfg[key]):
            cfg[key] = os.path.normpath(os.path.join(base, cfg[key]))
    cfg.setdefault("out_dir", os.path.join(base, "out"))
    return cfg


def get_camera(cfg, img, recalibrate=False):
    path = os.path.join(cfg["out_dir"], "camera.json")
    if os.path.exists(path) and not recalibrate:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return Camera.from_dict(d), [tuple(l) for l in d["lines"]], d
    t = time.time()
    cal = calibrate(img, cfg["roi"], cfg["lane_width"], dash_period=cfg.get("dash_period"),
                    dashes_aligned=cfg.get("dashes_aligned", True))
    extra = dict(lines=cal.lines, dash_period_m=cal.period, dash_length_m=cal.dash, rms_px=cal.rms,
                 vanishing_point=[float(v) for v in cal.vp], details=cal.details)
    cal.camera.save(path, extra)
    cv2.imwrite(os.path.join(cfg["out_dir"], "calibration.jpg"), draw(img, cal, cfg["roi"]))
    print("calibrated in %.0f s: rms %.2f px" % (time.time() - t, cal.rms))
    d = cal.camera.to_dict()
    d.update(extra)
    return cal.camera, cal.lines, d


def pct(x):
    return "–" if x is None else "%d%%" % round(100 * x)


def run(cfg, recalibrate=False):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    img = cv2.imread(cfg["image"])
    if img is None:
        raise SystemExit("cannot read image %s" % cfg["image"])
    cam, lines, cal = get_camera(cfg, img, recalibrate)
    W = cfg["lane_width"]
    lane_x = lanes_from_lines(lines, W)
    near = cam.ground_point([[cam.cx, cam.height_px - 1]])[0][1]
    y_zone = tuple(cfg.get("count_zone", (float(np.ceil(near)), 120.0)))
    scenarios = scenarios_from(cfg.get("scenarios"))
    n = cfg.get("snapshots", 150)
    mix = cfg.get("mix")
    hlw = cfg.get("heavy_lane_weight", (2.0, 1.2, 0.6, 0.2))
    occ = cfg.get("occluders", [])

    md = ["# Occlusion report: %s" % cfg.get("name", "site"), ""]
    md += ["## Camera (solved from lane markings)", "",
           "| | |", "|---|---|",
           "| height | %.1f m |" % cam.height,
           "| tilt down | %.1f° |" % np.degrees(cam.pitch),
           "| horizontal field of view | %.0f° |" % cam.fov_deg(),
           "| dash period / length (solved, not given) | %.1f m / %.1f m |" % (cal["dash_period_m"],
                                                                           cal["dash_length_m"]),
           "| reprojection error | %.2f px |" % cal["rms_px"],
           "| lanes | %d (lane 1 = leftmost) |" % len(lane_x),
           "| counting zone | %.0f–%.0f m from the pole |" % y_zone, ""]

    results = {}
    for sc in scenarios:
        recs = simulate(cam, lane_x, y_zone, sc, n, mix, hlw, occ)
        s = summarise(recs, len(lane_x))
        results[sc.name] = s
        cv2.imwrite(os.path.join(cfg["out_dir"], "heatmap_%s.jpg" % sc.name),
                    heatmap(img, cam, lane_x, W, y_zone, recs))
        md += ["## %s (%s, %g veh/km/lane)" % (sc.name, sc.label, sc.density), "",
               "Vehicles more than half hidden, and heavy vehicles with every camera-side axle visible:", "",
               "| lane | light hidden >50% | heavy hidden >50% | heavy: all axles seen |", "|---|---|---|---|"]
        for i, ln in enumerate(s["lanes"]):
            heavy_axles = None
            if ln["heavy"]:
                hv = [r for r in recs if r["lane"] == i and r["kind"] in HEAVY]
                heavy_axles = float(np.mean([r["axles_seen"] == 1 and r["axles_resolved"] for r in hv]))
            md.append("| %d | %s | %s | %s |" % (i + 1, pct(ln["light"] and ln["light"]["hidden"]),
                                                 pct(ln["heavy"] and ln["heavy"]["hidden"]), pct(heavy_axles)))
        md += ["", "All vehicles: %s more than half hidden, %s fully visible (n = %d)." % (
            pct(s["all"]["hidden"]), pct(s["all"]["fully_seen"]), s["all"]["n"]), ""]

    heights = cfg.get("what_if_heights")
    if heights:
        target = cam.axis_target()
        md += ["## What if the camera were higher or lower?", "",
               "Same lens and spot, aimed at the same road point. Share of vehicles more than half hidden:", "",
               "| height | " + " | ".join(sc.name for sc in scenarios) + " | heavy axles all seen (%s) |"
               % scenarios[-1].name, "|---" * (len(scenarios) + 2) + "|"]
        whatif = {}
        for hgt in heights:
            c2 = cam.aimed_at(target, height=hgt)
            row, last = [], None
            for sc in scenarios:
                s = summarise(simulate(c2, lane_x, y_zone, sc, max(n // 2, 30), mix, hlw, ()), len(lane_x))
                row.append(s["all"]["hidden"] if s["all"] else None)
                last = s
            whatif[hgt] = dict(hidden=row, heavy_axles=last["heavy_axles_all_seen"])
            md.append("| %g m%s | " % (hgt, " (now)" if abs(hgt - cam.height) < 0.6 else "") +
                      " | ".join(pct(x) for x in row) + " | %s |" % pct(last["heavy_axles_all_seen"]))
        results["what_if"] = whatif
        md.append("")

    md += ["## Assumptions", "",
           "- Flat, straight road; vehicles are boxes; painter's ordering by distance.",
           "- Vehicle sizes and the traffic mix are typical Thai values from `occplan/vehicles.py`.",
           "- What-if heights ignore that static occluders would move; they are left out there.",
           "- Not validated against labelled footage yet."]
    with open(os.path.join(cfg["out_dir"], "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(cfg["out_dir"], "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=float)
    print("report: %s" % os.path.join(cfg["out_dir"], "report.md"))


def main():
    ap = argparse.ArgumentParser(prog="occplan")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="calibrate, simulate and write the report")
    r.add_argument("config")
    r.add_argument("--recalibrate", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        run(load_config(a.config), a.recalibrate)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
