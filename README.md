# Flybrain Blind Guide

A robot dog that walks ahead of a blind person and says **"Stop. Coming from the left, 1
second."** when something is about to hit them. It sees with the fruit fly's own collision
circuit, wired from the FlyWire connectome, not with a trained network.

Built for the **Fly Brain & Tiny Machines** biocompute hackathon (Neuraffica, Berkeley,
Sat Dec 5 2026; submissions due **16:00**). This repo is the hackathon starter kit
([Neuraffica/flybrain](https://github.com/Neuraffica/flybrain), its own guide is in
[KIT_README.md](KIT_README.md)) plus our demo in [`demos/fly-flow/`](demos/fly-flow/).

---

## The idea in one minute

A guide robot has to answer one question many times a second: *is something coming at us,
from which side, and how soon?* That is exactly what the fly's looming pathway does, with a
few thousand neurons:

```
camera ──► T4 / T5 direction cells ──► LPLC2 looming units ──► giant fibre ──► STOP + voice
           (ON / OFF edges, 4 dirs)     (4 arms, all outward)    (integrates)     side, time to contact
```

- **T4/T5** cells each prefer one direction of motion. Which way they prefer is set by
  *where* their input neurons (Mi1, Tm3, Mi4, Mi9 / Tm1, Tm2, Tm4, Tm9) sit on the eye. We read
  those positions straight out of FlyWire (`kernels.py`).
- **LPLC2** fires only when motion goes *outward in all four directions at once*, i.e.
  something is growing in view. The robot's own bobbing and people walking *past* move the
  image one way, so they don't trigger it.
- How fast that signal grows gives a **time-to-contact forecast**; which unit fired gives the
  **side**. The laptop speaks the alert (macOS `say`).

Nothing is trained. RAFT optical flow is used only as the *ruler* that labels real recordings.

## The three hackathon rules, and where we stand

| Rule | Our test | Status |
|---|---|---|
| **The brain has to matter** | Same code on rewired (shuffled within cell-type blocks) and random wiring | ✅ Real wiring stops for 69/128 approaches; both shuffled copies stop for **0** |
| **Beat a baseline, with numbers** | Frame differencing (standard motion trigger) and Farneback dense optical flow, same false-stop budget | ⚠️ Mixed: see below |
| **Run it on a device** | The Bittle X walks and stops on the circuit's output | 🟡 Works in the simulator; not yet tried on the real robot |

### Results so far (synthetic walks: 8 × 3 min, 128 approaching objects, ≤ 1 false stop/min)

| Brain | Stopped in time | Warning before contact | AUC | Side error (−1..+1) | ms/frame |
|---|---|---|---|---|---|
| **Fly, FlyWire wiring** | 83/128 | **0.36 s** | 0.88 | **0.34** | 0.4 |
| Fly, rewired | 36/128 | 0.30 s | 0.66 | 0.46 | 0.4 |
| Fly, random | 45/128 | 0.23 s | 0.76 | 0.48 | 0.6 |
| Frame difference | 94/128 | 0.17 s | 0.89 | 0.66 | 0.01 |
| Farneback optical flow | 128/128 | 0.36 s | 1.00 | 0.16 | 0.13 |

**Honest reading:** the wiring clearly matters. Against frame differencing the fly warns
**twice as early** and knows the side much better, but misses more (83 vs 94 caught); overall ranking is now level (AUC 0.88 vs 0.89).
The motion readout (8 direction cells -> left/right, up/down) is fitted on drifting gratings for
every wiring alike; it rescues some signal from shuffled wiring too, so the gap is 0.88 vs
0.66 / 0.76 AUC rather than all-or-nothing. Dense optical flow beats
both; the fly circuit's case is that it's tiny (≈0.5 M ops/frame, no OpenCV) and could move onto
the robot's chip like the kit's `fly-escape` module. Don't pitch "better than optical flow".

Model settings were chosen on tuning walks (seeds 200–201) and scored on separate walks
(seeds 100–107). The ASSUMED timing constants and eye-column size were then searched on the
tuning walks only (`python -m fly_flow.tune`, 163 settings): tuning-walk AUC 0.87 → 0.97,
held-out 0.84 → 0.88 (part of the tuning gain was overfitting). The wiring was never tuned.

### Real footage (laptop webcam at 11 fps, labelled by RAFT)

RAFT optical flow on 240 px frames gives each moment a time to contact; "danger" is RAFT
TTC < 1 s or < 2 s (both fixed in advance; a 10% frame border is ignored so people leaving
the frame don't count). Same false-stop budget for every brain.

`walk.npz`: 75 s, a person crossing in front and walking at the camera.

| Brain | AUC @1 s | AUC @2 s | Danger windows caught @2 s |
|---|---|---|---|
| **Fly, FlyWire wiring** | **0.72** | **0.82** | **12/54** |
| Fly, rewired | 0.52 | 0.61 | 11/54 |
| Fly, random | 0.50 | 0.50 | 0/54 |
| Frame difference | 0.86 | 0.91 | 6/54 |
| Farneback optical flow | 0.86 | 0.89–0.91 | 15–27/54 |

The wiring still matters on real frames. At the same false-stop budget the fly catches twice
what frame differencing does, but ranks worse overall; Farneback is best. RAFT itself takes
86 ms/frame on a laptop CPU, 75× the fly circuit. (These real-footage scores predate the
grating-fitted motion readout; re-run `python -m fly_flow.raft recordings/*.npz` to refresh.) (`approach.npz`, a seated lean-in where any
motion means danger, is a weak test: fly 0.80 vs rewired 0.47 @2 s, frame difference 0.99.) Everything marked `ASSUMED` in the code is physiology or optics, not wiring.

---

## Get it running (10 minutes)

You need macOS or Linux, `git`, [`uv`](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
git clone https://github.com/Krishnan9074/Flybrain-blindguide.git
cd Flybrain-blindguide
uv sync
uv run pytest demos/fly-flow -q          # 5 tests, should all pass
```

The FlyWire-derived kernels are committed (`demos/fly-flow/src/fly_flow/kernels/*.json`),
so you do **not** need the 852 MB connectome download to run anything. To rebuild them:

```bash
uv run flybrain-data download --only annotations
uv run flybrain-data download --only column_assignment
uv run flybrain-data download --only connections      # 852 MB, ~15 min
uv run python -m fly_flow.kernels                      # prints each subtype's arms
```

## What to run

```bash
# 1. Benchmark every brain on synthetic walks (~5 min), writes bench_results.json
uv run fly-flow-bench

# 2. Watch it in the simulator: dashboard at http://127.0.0.1:8815
uv run fly-flow --mock --walk --open

# 3. Real camera, no robot. Records frames for RAFT. Run from your own Terminal (camera permission)
uv run fly-flow --watch --webcam 0 --duration 60 --record recordings/approach.npz --open

# 4. Score recordings against RAFT ground truth
uv run --with torch --with torchvision python -m fly_flow.raft recordings/*.npz

# 5. Record what the dog's camera sees, with the gait it was running (demos/fly-flow/README.md)
uv run fly-collect --probe && uv run fly-collect --name hallway --open

# 6. On the robot (Bittle X over Bluetooth, Grove Vision AI V2 camera on its own USB-C cable)
uv run flybrain-bittle ble-run -- uv run fly-flow --ble BittleXX --walk --i-have-space --open
```

**Audio:** alerts play in the ear the danger is on (left, right, or both for straight ahead)
through the Mac's current output, so connect AirPods and they're used automatically. Check the
ears with `uv run python -m fly_flow.voice`.

`--mirror` flips left/right for a demo where you face the webcam (your left is the camera's
right); leave it off when the camera points forward, as it does for a walker or on the robot.

Useful flags: `--brain fly-rewired` / `frame-diff/4` / `farneback-divergence/4` to film the
same scene with another brain, `--no-voice`, `--rotate` (mouth camera sits turned; default 90),
`--ttc-n` (time-to-contact exponent; default 15.2, the value `fly-flow-bench` fitted).

### Recording protocol (for the real-footage numbers)

Hold the camera at knee height, walk slowly forward and let it bob. Keep the path clear for the
first 6 s (it sets its stop threshold). Three 60 s clips into `recordings/`:

1. `approach.npz`: a person walks straight at the camera 4 to 5 times, from left, centre and right.
2. `passby.npz`: a person crosses in front, 1 to 2 m away, 4 to 5 times. It should *not* stop.
3. `mixed.npz`: hallway, a door swinging toward you, a soft ball rolled at it, people passing.

`recordings/` and `*.npz` are gitignored. Share clips some other way if needed.

### Leading the owner: `fly-lead` (rear camera)

The Petoi Intelligent Vision Sensor sits on the dog's back looking **backward** at the owner
(I2C Grove socket marked SCL SDA +5V GND). The robot's stock camera module reports the owner's
box; the fly's **pursuit circuit** (LC10a → AOTU019/AOTU025 → DNa02, 265 neurons from FlyWire,
the same one `fly-pursuit` and `dog-follow` use) turns "the owner is behind my left" into
"turn left", so the dog curves the way its owner walks and stays in front. If the owner falls
behind (small box) or isn't seen, it stands and says "Waiting for you."

```bash
uv run fly-lead --mock                                  # simulated owner veering and falling behind
uv run fly-lead --port /dev/cu.usbmodem1101             # real robot, legs still: watch and speak
uv run fly-lead --port /dev/cu.usbmodem1101 --walk --i-have-space
```

Untested on hardware: whether the stock firmware reads this sensor (it was written for the Grove
Vision AI), what it detects by default (faces / bodies), and the left/right sign (`--flip`).
The camera is started with its own lean-toward-target reaction **off** (`XCr~`) and switched
off at every exit; first runs on the floor, over USB (see `packages/flybrain-edge/NOTES.md`).

---

## Where things live

| Path | What |
|---|---|
| `demos/fly-flow/src/fly_flow/kernels.py` | Reads T4/T5 input positions and weights from FlyWire; builds rewired/random controls |
| `demos/fly-flow/src/fly_flow/kernels/*.json` | The built kernels (connectome, rewired, random) |
| `demos/fly-flow/src/fly_flow/motion.py` | The circuit: T4/T5 correlators → LPLC2 → side; baselines; `TTCForecast` |
| `demos/fly-flow/src/fly_flow/scene.py` | Synthetic walking camera with approaching and crossing objects (known answers) |
| `demos/fly-flow/src/fly_flow/bench.py` | Scores all brains at the same false-stop budget |
| `demos/fly-flow/src/fly_flow/raft.py` | RAFT labels real recordings; scores all brains against it |
| `demos/fly-flow/src/fly_flow/collect.py`, `cameras.py`, `dataset.py` | `fly-collect`: records camera frames + gait labels; reads sessions back |
| `firmware/xiao-esp32s3/flycam/` | JPEG camera firmware for the XIAO ESP32-S3 Sense (compiles; not yet run) |
| `demos/fly-flow/src/fly_flow/cli.py` | The robot loop: camera → brain → stop, back off, speak; `--record` |
| `demos/fly-flow/src/fly_flow/lead.py` | `fly-lead`: rear camera on the owner → pursuit circuit → walk the owner's way |
| `demos/fly-flow/src/fly_flow/voice.py` | Spoken alerts panned to the danger's side |
| `demos/fly-flow/README.md` | Short technical notes for the demo |
| everything else | The Neuraffica starter kit (robot link, data tools, other demos) |

## Open work, in priority order

1. **More real recordings** with the camera facing *forward* at knee height while walking
   (ours so far look up at the ceiling). Score: `python -m fly_flow.raft recordings/*.npz`.
2. **Real robot run.** Plug the Grove Vision AI V2 into the laptop by its own USB-C cable (it
   shows as `/dev/cu.wchusbserial…`), robot over Bluetooth. Film one approach and one pass-by.
3. **Video before 16:00:** robot stopping + voice, the results table, the rewired brain failing
   on the same scene. Upload unlisted to YouTube, submit via the form on the Flydeck page.
4. Stretch: port the circuit to C for the robot's ESP32, as `firmware/bittle/fly_escape` does.

## Known gaps

- The robot's own camera was not connected in our first session; only the laptop webcam path is tested on real frames.
- Temporal filters (which inputs are fast/slow, ON/OFF) and the 5° per eye column are assumptions from the literature, not from the wiring.
- Synthetic walks are a model of a Bittle's gait; real numbers may differ.

## Credits and license

FlyWire FAFB v783 (Dorkenwald et al. 2024; Schlegel et al. 2024, Nature) and eye-column
assignments (Matsliah et al. 2024, Nature), CC BY 4.0. RAFT: Teed & Deng 2020 (torchvision).
Starter kit © 2026 Neuraffica, Inc., PolyForm Noncommercial 1.0.0. See [LICENSE.md](LICENSE.md),
which applies to this whole repository.
