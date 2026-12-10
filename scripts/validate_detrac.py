"""Check the planner against UA-DETRAC: does it predict how often vehicles are badly hidden?

For each sequence in configs/detrac.yaml:
  1. calibrate the camera from the annotated cars (lane dashes are too faint in most clips)
  2. fit every annotated box with a 3-D vehicle box -> ground positions, lanes, density, mix
     (box IoU of the fit is a check on the calibration)
  3. replay: recompute DETRAC's box-overlap occlusion from the fitted 3-D boxes
  4. predict: simulate random traffic with only the measured density and mix, and compare
     the share of heavily occluded vehicles (>50%, DETRAC's "heavy") with the annotations

    python scripts/fetch_detrac.py get MVI_40191 ...      (frames, see that script)
    python scripts/validate_detrac.py [configs/detrac.yaml] [--only MVI_40191]
"""
import argparse
import json
import os
import sys
import time
import zipfile

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from occplan import detrac  # noqa: E402
from occplan.carcal import calibrate_from_cars  # noqa: E402
from occplan.camera import Camera  # noqa: E402
from occplan.traffic import Scenario, snapshot  # noqa: E402
from occplan.vehicles import HEAVY  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "detrac")
HEAVY_OCC = 0.5


def background(seq):
    d = os.path.join(DATA, "frames", seq)
    imgs = [cv2.imread(os.path.join(d, f)) for f in sorted(os.listdir(d))]
    return np.median(np.stack(imgs), axis=0).astype(np.uint8)


def car_tracks(ann):
    """Complete, unoccluded, not-ignored car boxes grouped by track: [(frame, box), ...]."""
    tr = {}
    for num in sorted(ann["frames"]):
        occ = detrac.frame_occlusion(ann["frames"][num])
        for t in ann["frames"][num]:
            if (t["type"] == "car" and t["trunc"] == 0 and occ[t["id"]] == 0
                    and all(r[4] != detrac.BY_OTHER for r in t["regions"])
                    and not detrac.in_ignored(t["box"], ann["ignored"])):
                tr.setdefault(t["id"], []).append((num, t["box"]))
    return list(tr.values())


def camera_for(seq, img, site, ann, out):
    """Camera solved from the annotated cars (occplan.carcal); lane marks are too faint in most
    DETRAC clips for occplan.calibrate (see README)."""
    path = os.path.join(out, "camera.json")
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        return Camera.from_dict(d), d
    t = time.time()
    h, w = img.shape[:2]
    cal = calibrate_from_cars(car_tracks(ann), w, h)
    extra = dict(method="cars", box_error_px=cal.rms, car_iou=cal.iou, tracks=cal.n_tracks)
    cal.camera.save(path, extra)
    print("  calibrated from %d car tracks in %.0f s: box error %.1f px, IoU %.2f"
          % (cal.n_tracks, time.time() - t, cal.rms, cal.iou))
    d = cal.camera.to_dict()
    d.update(extra)
    return cal.camera, d


def fit_annotations(cam, ann, every):
    """Per annotated target (sampled frames): fitted ground position and DETRAC occlusion."""
    recs = []
    for num in sorted(ann["frames"])[::every]:
        occ = detrac.frame_occlusion(ann["frames"][num])
        for t in ann["frames"][num]:
            kind = detrac.KIND.get(t["type"], "car")
            p = detrac.place(cam, t["box"], kind)
            if p is None:
                continue
            x, y, fitted, iou = p
            recs.append(dict(frame=num, id=t["id"], kind=kind, x=x, y=y, iou=iou, fitted=fitted,
                             box=t["box"], occ=occ[t["id"]],
                             occ_other=detrac.annotated_occlusion(t, (detrac.BY_OTHER,)), trunc=t["trunc"],
                             ign=detrac.in_ignored(t["box"], ann["ignored"])))
    return recs


def replay(cam, recs):
    """DETRAC occlusion recomputed from our fitted 3-D boxes, frame by frame."""
    from occplan.traffic import Vehicle
    from occplan.vehicles import VEHICLES
    by_frame = {}
    for i, r in enumerate(recs):
        by_frame.setdefault(r["frame"], []).append(i)
    out = np.full(len(recs), np.nan)
    for idx in by_frame.values():
        vs = [Vehicle(i + 1, recs[i]["kind"], 0, recs[i]["x"], recs[i]["y"], VEHICLES[recs[i]["kind"]])
              for i in idx]
        occ = detrac.box_occlusion(cam, vs)
        for i in idx:
            out[i] = occ.get(i + 1, np.nan)
    return out


def lanes(recs, w):
    """Lane centres where vehicles actually drive: peaks of the lateral position histogram,
    at least 0.7 lane widths apart. Works across a median, unlike a grid of lane lines."""
    xs = np.array([r["x"] for r in recs])
    lo, hi = np.percentile(xs, [1, 99])
    edges = np.arange(lo - w, hi + w, 0.25)
    hist, _ = np.histogram(xs, edges)
    k = np.exp(-0.5 * (np.arange(-8, 9) * 0.25 / (0.25 * w)) ** 2)
    smooth = np.convolve(hist, k / k.sum(), "same")
    centres = (edges[:-1] + edges[1:]) / 2
    peaks = []
    for i in np.argsort(-smooth):
        if smooth[i] < 0.15 * smooth.max():
            break
        if all(abs(centres[i] - p) >= 0.7 * w for p in peaks):
            peaks.append(centres[i])
    return sorted(peaks)


def lane_index(x, lane_x, w):
    d = np.abs(np.asarray(lane_x) - x)
    i = int(d.argmin())
    return i if d[i] <= 0.6 * w else None


def eligible(r, zone):
    return r["trunc"] == 0 and not r["ign"] and zone[0] <= r["y"] <= zone[1]


def gaps(recs):
    """Bumper-to-bumper gaps between successive vehicles in the same lane and frame, metres."""
    from occplan.vehicles import VEHICLES
    by = {}
    for r in recs:
        if r["lane"] is not None and not r["ign"]:
            by.setdefault((r["frame"], r["lane"]), []).append(r)
    out = []
    for rs in by.values():
        rs.sort(key=lambda r: r["y"])
        for a, b in zip(rs[:-1], rs[1:]):
            out.append(b["y"] - a["y"] - (VEHICLES[a["kind"]]["l"] + VEHICLES[b["kind"]]["l"]) / 2)
    return np.array(out)


def predict(cam, lane_x, zone, traffic, ignored_boxes, n, seed=0):
    """Random traffic with the measured per-lane density, per-lane mix, gaps and sideways spread."""
    rng = np.random.RandomState(seed)
    occs, per_lane = [], [[] for _ in lane_x]
    sc = Scenario("measured", np.mean(traffic["lane_density"]), min_gap=traffic["min_gap"])
    mix = {}
    for m in traffic["lane_mix"]:
        for k, v in m.items():
            mix[k] = mix.get(k, 0) + v
    for _ in range(n):
        vs = snapshot(rng, lane_x, zone, sc, mix, sway=traffic["sway"], lane_mix=traffic["lane_mix"],
                      lane_density=traffic["lane_density"])
        keep = []
        for v in vs:
            b, inside = detrac.projected_box(cam, v)
            if b is None or detrac.in_ignored(b, ignored_boxes):
                continue
            keep.append((v, inside))
        occ = detrac.box_occlusion(cam, [v for v, _ in keep])
        for v, inside in keep:
            if inside and zone[0] <= v.y <= zone[1]:
                occs.append(occ[v.vid])
                per_lane[v.lane].append(occ[v.vid])
    return np.array(occs), [np.array(p) for p in per_lane]


def share(a, lo, hi=1.01):
    return float(((a > lo) & (a <= hi)).mean()) if len(a) else float("nan")


def run_seq(seq, site, xml, args):
    out = os.path.join(DATA, "out", seq)
    os.makedirs(out, exist_ok=True)
    img = background(seq)
    cv2.imwrite(os.path.join(out, "background.jpg"), img)
    ann = detrac.parse(xml)
    cam, cal = camera_for(seq, img, site, ann, out)
    recs = fit_annotations(cam, ann, args.every)
    W = site["lane_width"]

    # The zone where annotated vehicles are complete and not ignored, 10th-90th percentile of Y.
    clean = [r for r in recs if r["trunc"] == 0 and not r["ign"]]
    zone = tuple(np.percentile([r["y"] for r in clean], [10, 90]))
    lane_x = lanes(clean, W)
    for i, r in enumerate(recs):
        r["i"] = i
        r["lane"] = lane_index(r["x"], lane_x, W)
    obs = [r for r in recs if eligible(r, zone) and r["lane"] is not None]

    # Measured traffic, per lane: density (vehicles per km, truncated ones included), mix of
    # vehicle classes, sideways spread, and the shortest gaps drivers keep.
    frames = sorted({r["frame"] for r in recs})
    in_zone = [r for r in recs if zone[0] <= r["y"] <= zone[1] and r["lane"] is not None and not r["ign"]]
    km = (zone[1] - zone[0]) / 1000.0
    lane_density = [sum(r["lane"] == i for r in in_zone) / len(frames) / km for i in range(len(lane_x))]
    lane_mix = [{} for _ in lane_x]
    for r in in_zone:
        lane_mix[r["lane"]][r["kind"]] = lane_mix[r["lane"]].get(r["kind"], 0) + 1
    mix = {}
    for m in lane_mix:
        for k, v in m.items():
            mix[k] = mix.get(k, 0) + v
    density = float(np.mean(lane_density))
    sway = float(np.std([r["x"] - lane_x[r["lane"]] for r in in_zone]))

    rep = replay(cam, recs)
    o_occ = np.array([r["occ"] for r in obs])
    r_occ = np.array([rep[r["i"]] for r in obs])
    g = gaps(recs)
    min_gap = float(np.clip(np.percentile(g, 5), 1.0, None)) if len(g) >= 20 else 2.0
    traffic = dict(lane_density=lane_density, lane_mix=lane_mix, min_gap=min_gap, sway=sway)
    p_occ, p_lane = predict(cam, lane_x, zone, traffic, ann["ignored"], args.snapshots)
    # The same, with the planner's default assumptions instead (one density, heavy vehicles in
    # every lane, 0.25 m sway): how much does measuring the traffic matter?
    naive = dict(lane_density=[density] * len(lane_x), lane_mix=[mix] * len(lane_x), min_gap=min_gap, sway=0.25)
    n_occ, _ = predict(cam, lane_x, zone, naive, ann["ignored"], args.snapshots)

    lanes_out = []
    for i in range(len(lane_x)):
        o = np.array([r["occ"] for r in obs if r["lane"] == i])
        lanes_out.append(dict(n=len(o), observed=share(o, HEAVY_OCC), predicted=share(p_lane[i], HEAVY_OCC)))

    res = dict(seq=seq, site=site["name"], height=cam.height, hfov=cam.fov_deg(), pitch=float(np.degrees(cam.pitch)),
               calib_box_error=cal["box_error_px"], calib_iou=cal["car_iou"],
               zone=list(map(float, zone)), lanes=len(lane_x), density=density, min_gap=min_gap,
               gap_median=float(np.median(g)) if len(g) else None,
               heavy_share=sum(v for k, v in mix.items() if k in HEAVY) / max(sum(mix.values()), 1),
               box_iou=float(np.median([r["iou"] for r in clean])),
               n_obs=len(obs), n_pred=len(p_occ),
               observed=dict(heavy=share(o_occ, HEAVY_OCC), partial=share(o_occ, 0.0, HEAVY_OCC),
                             mean=float(o_occ.mean()),
                             hidden_by_other=share(np.array([r["occ_other"] for r in obs]), 0.0)),
               replay=dict(heavy=share(r_occ, HEAVY_OCC), partial=share(r_occ, 0.0, HEAVY_OCC),
                           mean=float(np.nanmean(r_occ)),
                           corr=float(np.corrcoef(o_occ, np.nan_to_num(r_occ))[0, 1])),
               predicted=dict(heavy=share(p_occ, HEAVY_OCC), partial=share(p_occ, 0.0, HEAVY_OCC),
                              mean=float(p_occ.mean())),
               naive=dict(heavy=share(n_occ, HEAVY_OCC), partial=share(n_occ, 0.0, HEAVY_OCC),
                          mean=float(n_occ.mean())),
               sway=sway, per_lane=lanes_out)

    # Overlay for a visual check (local only): annotated boxes green, fitted 3-D boxes red.
    num = sorted(ann["frames"])[0]
    fr = os.path.join(DATA, "frames", seq, "img%05d.jpg" % num)
    vis = cv2.imread(fr) if os.path.exists(fr) else img.copy()
    for r in recs:
        if r["frame"] != num:
            continue
        for b, c in ((r["box"], (0, 255, 0)), (r["fitted"], (0, 0, 255))):
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[0] + b[2]), int(b[1] + b[3])), c, 1)
    cv2.imwrite(os.path.join(out, "fit.jpg"), vis)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def pct(x):
    return "–" if x != x else "%d%%" % round(100 * x)


def report(results, md_path, png_path):
    """Markdown table + scatter (annotated vs replay / predicted) for docs/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obs = np.array([r["observed"]["heavy"] for r in results]) * 100
    rep = np.array([r["replay"]["heavy"] for r in results]) * 100
    pred = np.array([r["predicted"]["heavy"] for r in results]) * 100
    naive = np.array([r["naive"]["heavy"] for r in results]) * 100
    ink, ink2, grid = "#1a1a1a", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(4.4, 3.6), dpi=200)
    top = max(5.0, float(np.ceil(max(rep.max(), pred.max(), obs.max()) / 5) * 5))
    ax.plot([0, top], [0, top], color=ink2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(top * 0.5, top * 0.6, "planner = annotated", color=ink2, fontsize=6.5, ha="right", va="bottom")
    ax.scatter(obs, rep, s=22, color="#257de0", edgecolor="white", linewidth=1, zorder=3,
               label="replay: real positions, our 3-D boxes")
    ax.scatter(obs, pred, s=22, color="#f47230", edgecolor="white", linewidth=1, zorder=3, marker="D",
               label="prediction: random traffic, measured density/mix")
    ax.set_xlim(-0.5, top)
    ax.set_ylim(-0.5, top)
    ax.set_xlabel("annotated in UA-DETRAC (%)", color=ink, fontsize=7.5)
    ax.set_ylabel("planner (%)", color=ink, fontsize=7.5)
    ax.set_title("Vehicles more than half hidden, %d DETRAC sequences" % len(results), color=ink,
                 fontsize=8.5, loc="left")
    ax.tick_params(colors=ink2, labelsize=7, length=0)
    ax.grid(color=grid, lw=0.6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(loc="upper left", fontsize=6.5, frameon=False, labelcolor=ink)
    fig.text(0.01, 0.01, "One point per sequence; DETRAC box-overlap measure. Light to moderate traffic only (no jams).\n"
             "Data: UA-DETRAC (Wen et al., CVIU 2020).", color=ink2, fontsize=5.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(png_path)

    def mae(a):
        return float(np.mean(np.abs(a - obs)))

    lines = ["# UA-DETRAC check", "",
             "Generated by `scripts/validate_detrac.py`. Share of vehicles more than half hidden "
             "(DETRAC's box-overlap measure, hidden by other annotated vehicles), per sequence.", "",
             "| sequence | camera height (solved) | box IoU of fit | veh/km/lane | annotated | replay | "
             "predicted | predicted, default traffic |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append("| %s | %.1f m | %.2f | %.0f | %s | %s | %s | %s |" % (
            r["seq"], r["height"], r["box_iou"], r["density"], pct(r["observed"]["heavy"]),
            pct(r["replay"]["heavy"]), pct(r["predicted"]["heavy"]), pct(r["naive"]["heavy"])))
    lines += ["", "Mean absolute error against the annotations, percentage points: replay %.1f, "
              "predicted %.1f, predicted with default traffic %.1f." % (mae(rep), mae(pred), mae(naive)),
              "Mean share of partly hidden vehicles (0-50%%): annotated %.0f%%, replay %.0f%%, predicted %.0f%%." % (
                  100 * np.mean([r["observed"]["partial"] for r in results]),
                  100 * np.mean([r["replay"]["partial"] for r in results]),
                  100 * np.mean([r["predicted"]["partial"] for r in results])), ""]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default=os.path.join(ROOT, "configs", "detrac.yaml"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--every", type=int, default=5, help="use every Nth annotated frame")
    ap.add_argument("--snapshots", type=int, default=150)
    ap.add_argument("--report-only", action="store_true", help="redraw docs/ from the last summary.json")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.report_only:
        with open(os.path.join(DATA, "out", "summary.json")) as f:
            results = json.load(f)
        report(results, os.path.join(ROOT, "docs", "detrac_check.md"), os.path.join(ROOT, "docs", "detrac_check.png"))
        return
    z = zipfile.ZipFile(os.path.join(DATA, "train-annos-xml.zip"))
    results = []
    for site in cfg["sites"]:
        for seq in site["sequences"]:
            if args.only and seq not in args.only:
                continue
            if not os.path.isdir(os.path.join(DATA, "frames", seq)):
                print(seq, "no frames, skipped")
                continue
            print(seq, "...")
            try:
                res = run_seq(seq, site, z.read("DETRAC-Train-Annotations-XML/%s.xml" % seq), args)
            except Exception as e:  # one bad calibration should not stop the rest
                print("  failed:", e)
                continue
            results.append(res)
            print("  h %.1f m, IoU %.2f, %.0f veh/km/lane, gap p5 %.1f m med %.1f m | heavy: obs %s replay %s pred %s naive %s"
                  % (res["height"], res["box_iou"], res["density"], res["min_gap"], res["gap_median"] or -1,
                     pct(res["observed"]["heavy"]),
                     pct(res["replay"]["heavy"]), pct(res["predicted"]["heavy"]), pct(res["naive"]["heavy"])))
    with open(os.path.join(DATA, "out", "summary.json"), "w") as f:
        json.dump(results, f, indent=1)
    if results and not args.only:
        report(results, os.path.join(ROOT, "docs", "detrac_check.md"), os.path.join(ROOT, "docs", "detrac_check.png"))


if __name__ == "__main__":
    main()
