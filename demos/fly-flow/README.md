# Fly flow: a visual emergency brake

A Bittle X walks. The camera in its mouth feeds the fly's looming pathway, and when something
comes at the robot it stops and backs off. Things passing by, and the robot's own bobbing,
should not stop it. This is the problem a robot vacuum, a warehouse robot or a toy robot near
a child has, solved the way a fly solves it.

## The circuit (all from FlyWire FAFB v783)

1. **T4 (ON) and T5 (OFF), subtypes a-d.** For every T4/T5 neuron we take its inputs (Mi1,
   Tm3, Mi4, Mi9 for T4; Tm1, Tm2, Tm4, Tm9 for T5), look up each input's eye column
   (Matsliah et al. 2024) and measure where that input type sits relative to the cell. That
   offset, with the synapse count and transmitter sign, is the cell's spatial kernel
   (`kernels.py`). It is what makes T4a prefer one direction and T4b the opposite.
2. **Correlation.** Fast inputs drive, delayed Mi9/Tm9 must coincide with them (multiply),
   delayed Mi4 divides (`motion.py`). Which inputs are fast or slow, ON or OFF, is physiology,
   not wiring: it is marked ASSUMED in the code. One eye column is scaled to ~2.7 camera
   pixels (5 deg per column, 60 deg camera over 32 px).
3. **LPLC2.** A 2 x 2 grid of units (a real LPLC2 sees ~60 deg, the whole camera view), each
   firing only when its four arms all see outward motion. Translation and rotation (walking)
   drive two arms at most.
4. **Giant fibre.** A leaky integrator over LPLC2 (applied to every brain alike in the benchmark).

Nothing is trained. Each subtype's preferred direction is measured once with drifting gratings.
The settings above (grid, pooling, combining rule) were picked on tuning walks (seeds
200-201); the benchmark scores on separate walks (seeds 100-107).

On top, for a blind walker: the side the looming comes from (which LPLC2 unit wins), a
time-to-contact forecast from how fast the signal grows (`TTCForecast`), and a spoken alert.

## The three rules

| Rule | How |
|---|---|
| The brain matters | `fly-rewired`: within every input-type -> subtype block, which neuron feeds which is shuffled (degrees kept). `fly-random`: inputs drawn from any type. Same code, same calibration. |
| Beat a baseline, with numbers | `frame-diff` (the standard motion trigger) and `farneback-divergence` (dense optical flow, OpenCV). Same false-stop budget for all. RAFT labels real recordings. |
| On a device | The Bittle walks and stops on the circuit's output, over Bluetooth or USB. |

## Results on the synthetic walks (8 x 3 min, 128 approaches, <= 1 false stop per minute)

| Brain | Stopped in time | Warning before contact | AUC | Side error | ms/frame |
|---|---|---|---|---|---|
| fly, FlyWire wiring | 69/128 | **0.34 s** | 0.83 | **0.39** | 1.1 |
| fly, rewired | 0/128 | - | 0.50 | - | 1.2 |
| fly, random | 0/128 | - | 0.50 | - | 2.1 |
| frame difference (best grid) | 94/128 | 0.17 s | 0.89 | 0.66 | 0.01 |
| Farneback dense flow (best grid) | 128/128 | 0.36 s | 1.00 | 0.16 | 0.13 |

Scrambling the wiring destroys it (same code, same calibration). Against frame differencing
the fly warns twice as early and knows the side much better, but misses more. Dense optical
flow beats both; the fly circuit is the one small enough to move onto the robot's chip.

## Run it

```bash
uv run python -m fly_flow.kernels            # once: builds the kernels from FlyWire (needs the data)
uv run fly-flow-bench                         # every brain on 3 synthetic 3-minute walks
uv run fly-flow --mock --walk --open          # the simulator
uv run fly-flow --watch --record walk1.npz --open      # real mouth camera, no robot, record
uv run --with torch --with torchvision python -m fly_flow.raft walk1.npz   # RAFT scores it
uv run flybrain-bittle ble-run -- uv run fly-flow --ble BittleXX --walk --i-have-space --open
```

`--brain` picks the brain on the robot too, so the same run can be filmed with the baseline.
`--webcam 0` uses the laptop camera instead of the mouth camera.
