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

## Use

```bash
pip install -r requirements.txt
python -m occplan run configs/example.yaml        # calibration is cached in out_dir/camera.json
python -m occplan run configs/example.yaml --recalibrate
python -m unittest discover tests                 # ~75 s: the calibration round trip is slow
python scripts/make_docs.py                       # the synthetic README picture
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
  not measurements from a specific road.
- What-if heights keep the lens and aim at the same road point. They drop static occluders, because a
  pole or tree would be somewhere else in the new image.
- **The occlusion numbers are not yet checked against labelled footage.** That is the next step.

## Next

- [ ] Validate predicted occlusion against labelled data (UA-DETRAC has per-vehicle occlusion labels) and my own Thai overpass footage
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
