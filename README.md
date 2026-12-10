# occlusion-planner

**Before you mount a traffic camera, find out how much traffic it will not see.**

Overhead traffic cameras lose vehicles behind other vehicles: a pickup behind a container truck,
a car between two trailers, whole lanes in a jam. Detection models cannot recover what is not in
the pixels, so the cheapest fix is choosing the pole height and position before installation.
This tool predicts, for one camera view, what share of vehicles in each lane will be more than
half hidden in free flow, dense traffic and a jam, and how that changes if the pole were higher
or lower.

It trains no model. It is geometry plus Monte Carlo traffic:

1. **Calibrate from the lane markings.** Give an empty-road image, a polygon around one carriageway
   and the lane width. The camera's focal length, tilt and height come out of the dash pattern, with no
   pole height and no lens spec needed.
2. **Fill the lanes with random Thai traffic.** Cars, pickups, caged pickups, vans, buses, 6- and
   10-wheel trucks, semi-trailers and full trailers, with trucks favouring the slow left lanes.
3. **Render through the camera** as boxes into an id buffer, then count what each vehicle still shows:
   its visible area and whether every axle on the camera side is visible and far enough apart to count.

![What a jam looks like from an 8 m and a 16 m pole](docs/what_if_height.jpg)

*Synthetic example (no footage): the same road and lens from an 8 m and a 16 m pole. In a jam,
82% of vehicles are more than half hidden from 8 m and 45% from 16 m. The lane nearest the pole is
the least hidden.*

## Calibration without knowing the camera

Lane width alone does not fix a camera: focal length can trade against how far the dashes of one lane line
are shifted along the road relative to the next. Two facts close that gap:

- Along a lane line, `1 / (distance from the vanishing point)` is linear in road distance, so dash
  starts are evenly spaced in that measure. That numbers the dashes even when some are missing.
- On Thai motorways the dashes of neighbouring lane lines start side by side (`dashes_aligned`). If they
  do not, give the dash period instead.

Then one least-squares solve fits focal length, yaw, pitch, roll, height, dash period and dash length to
the dash endpoints and road edges.

**How well it works**

| check | result |
|---|---|
| Round trip: draw markings from a known camera (11.0 m, f = 1500 px, 9.0° tilt), calibrate the picture | 11.07 m, f = 1514 px, 8.97° tilt, dash period 12.07 m (true 12) |
| Real motorway CCTV frame (footage not published) | 0.42 px reprojection error; solved dash 3.3 m every 12.4 m, which is close to the common 3 m + 9 m pattern. That pattern was never given to the solver |
| Real frame, scale check | a simulated 6-wheel truck box drawn where a real box truck stands matches its outline |

The solved dash length runs about 0.2 m long because mark edges are blurred. Everything scales with the
lane width you give: a 3.5 m lane instead of 3.6 m changes height and distances by 3%.

## Checked against UA-DETRAC

[UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac) has 60 labelled training clips
from Beijing and Tianjin overpasses, and each vehicle box records which other vehicles overlap it.
I took the 26 daytime-ish clips that look along the road and asked three questions per clip:

1. **Can the camera be solved without measuring anything?** Lane dashes are too faint in most of these short,
   960x540 clips: lane-mark calibration worked on 1 of 26. There it gives 6.1 m dashes every 15 m when told
   the Chinese standard 15 m period, matching the 6 m + 9 m rule. So there is a second calibrator,
   [`occplan/carcal.py`](occplan/carcal.py). It solves the camera from the labelled cars, using a typical
   car size, straight tracks and steady speed over a few seconds. It fits every clip, and the fitted 3-D boxes
   overlap the labelled boxes with a median IoU of 0.85 (0.79-0.91). Its weak spot: car boxes pin the
   view geometry but not the along-road scale (on the one clip with usable dashes it reads them as twice
   as long). Occlusion depends on the view, not on metres, so it is good enough for this check. It is not
   a substitute for lane marks when you need distances.
2. **Replay: put 3-D boxes where the real vehicles were. Does the occlusion match the labels?** Yes. The share
   of vehicles more than half hidden is within 0.8 percentage points of the labels on average.
3. **Predict: throw random traffic with only the measured density, lane mix, gaps and sideways spread
   into the same view.** That is what the planner does before a camera exists. It lands within 2.4 points
   on average and leans high (above the labels on 21 of 26 clips). The worst clip, a bus stop (MVI_20064),
   predicts 13% against 3% labelled and 5% replayed. There, the measured lane mix made it worse than the
   defaults (8%), so random placement of buses is still too crude.

![Labelled vs replayed vs predicted share of vehicles more than half hidden](docs/detrac_check.png)

Per-clip numbers: [`docs/detrac_check.md`](docs/detrac_check.md). Things this check turned up:

- DETRAC's `occlusion_status` means 0 = hidden by that other vehicle, 1 = *this* vehicle is the one in front,
  -1 = hidden by something unlabelled (hedges, poles). Annotators often marked only one side of a pair, so
  [`frame_occlusion`](occplan/detrac.py) reads both sides. Counting status 1 as occlusion, as I first did,
  made clips with roadside hedges look badly occluded.
- Lane mix matters more than density. Putting a clip's buses in every lane instead of their own lane
  raised the predicted heavy occlusion from 9% to 15% on MVI_20052 (labelled: 0%, replay: 4%). So the planner now takes a measured per-lane mix and
  density when you have them (`snapshot(..., lane_mix=, lane_density=)`).
- Partial occlusion (hidden 1-50%) is over-predicted: 18-20% against 9% labelled. Annotators seem to skip small
  overlaps, and a box is a coarse outline of a car.

**What this does not show:** DETRAC traffic is light to moderate (at most 6% of vehicles more than half hidden).
The jam numbers, where the planner matters most, are still unchecked. Clips are from China; the default traffic mix is
Thai. Frames and labels are not in this repo: [`scripts/fetch_detrac.py`](scripts/fetch_detrac.py)
range-reads about 30 MB of frames out of the 9.2 GB archive.

## Use

```bash
pip install -r requirements.txt
python -m occplan run configs/example.yaml        # calibration is cached in out_dir/camera.json
python -m occplan run configs/example.yaml --recalibrate
python -m unittest discover tests                 # ~3 min: the calibration round trips are slow
python scripts/make_docs.py                       # the synthetic README picture

# UA-DETRAC check (data goes to data/detrac/, not committed)
curl -L -o data/detrac/train-annos-xml.zip "https://drive.usercontent.google.com/download?id=1f22g3puG164gemY_njcPG8beuCcuMjqb&export=download&confirm=t"
python scripts/fetch_detrac.py get MVI_40243 MVI_40244 --every 40 --max 15
python scripts/validate_detrac.py                 # ~2 min per clip; writes docs/detrac_check.*
```

To make an empty-road image from a video, take the per-pixel median of frames a few seconds apart
from one fixed view. If the camera is PTZ, split the clip at view changes first. The config is
commented in [`configs/example.yaml`](configs/example.yaml).

Output in `out_dir`: `report.md` (tables per lane and scenario, what-if heights), `results.json`,
`calibration.jpg` (solved lane lines and a 10 m grid over your image) and `heatmap_<scenario>.jpg`.

## Limits (read before trusting a number)

- Flat straight road, vehicles are boxes, painter's ordering by distance. Curves, grades, cab and
  trailer shapes and loads sticking out are not modelled.
- Vehicle sizes, traffic mix and densities are typical values (`occplan/vehicles.py`, `occplan/traffic.py`),
  not measurements from a specific road, unless you pass measured per-lane values.
- What-if heights keep the lens and aim at the same road point. They drop static occluders, because a
  pole or tree would be somewhere else in the new image.
- **Checked against labelled footage only in light-to-moderate traffic** (UA-DETRAC, above). Jam numbers
  are unchecked, and in light traffic the predictions run about 2 points high.

## Next

- [x] Check predicted occlusion against UA-DETRAC labels (light to moderate traffic)
- [ ] Check jams: label occlusion in congested Thai overpass footage I am allowed to publish
- [ ] Combine lane-mark and car-track calibration in one solve (marks fix scale, cars cover the whole frame)
- [ ] Stop-and-go traffic from SUMO instead of independent random gaps
- [ ] What-if lateral position (median vs roadside pole) and lens choice
- [ ] Faster calibration (it searches dash alignments by brute force, ~60 s)
- [ ] A small web demo

## How this was built

Written with an AI coding assistant (Claude Code). I chose the problem from field work with roadside
cameras and decided the approach: calibrate from markings, model occlusion instead of training a
detector, and report what share is hidden rather than just draw boxes. I also chose the checks above.
The code and every number in this README were run and checked on my machine.

## License

MIT
