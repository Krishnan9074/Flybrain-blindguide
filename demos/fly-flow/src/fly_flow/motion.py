"""The fly's motion pathway on camera frames: T4/T5 direction cells -> LPLC2 looming units.

Per frame (grayscale, H x W, one pixel = one eye column):

  1. photoreceptors/lamina: transient contrast  hp = I - lowpass(I); ON = relu(hp), OFF = relu(-hp)
  2. T4a-d (ON) and T5a-d (OFF): each subtype sums its input types, each read at the input's
     connectome offset (kernels.py), through that type's temporal filter, with its transmitter
     sign and synapse weight; output relu(.)^2.
  3. each subtype's preferred direction is measured once with drifting gratings (calibrate()),
     so flow(p) = sum_s r_s(p) * unit(pref_s). Nothing is trained.
  4. LPLC2: a grid of units; each has four arms (left, right, up, down of its centre) and
     fires only if all four see OUTWARD motion (geometric mean). Translation or rotation of the
     whole view (a walking robot's bobbing) drives at most two arms, so it is rejected.

ASSUMED (physiology, not in the wiring diagram; Behnia 2014, Arenz 2017, Strother 2017, Borst 2020):
  ON/OFF polarity and fast/slow filtering of each input type, in TEMPORAL below. Mi9 is an
  OFF-centre cell that feeds the ON pathway, so its channel is inverted ON.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources

import numpy as np

# input type -> (channel, lowpass alpha per frame; 1 = no delay). ASSUMED, see docstring.
TEMPORAL = {
    "Mi1": ("on", 1.0), "Tm3": ("on", 1.0), "Mi4": ("on", 0.5), "Mi9": ("-on", 0.5),
    "Tm1": ("off", 1.0), "Tm2": ("off", 1.0), "Tm4": ("off", 1.0), "Tm9": ("off", 0.5),
}
HP_ALPHA = 0.2  # photoreceptor adaptation (lowpass subtracted from the input)
BORDER = 3  # pixels ignored at the edge (shifts wrap around)
GAIN = 20.0  # ASSUMED strength of the multiplicative arms
COMBINE = "correlate"  # or "facilitate": exc x (1 + GAIN fac) / (1 + GAIN shunt)


def load_kernels(variant: str = "connectome") -> dict:
    path = resources.files("fly_flow").joinpath(f"kernels/kernels_{variant}.json")
    k = json.loads(path.read_text())
    k.pop("_meta", None)
    return k


def sample(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """out[p] = img[p + (dx, dy)], bilinear. Edge pixels repeat beyond the frame: wrapping
    would copy one edge onto the other and make a unit on the right see an object on the left."""
    import cv2

    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


@dataclass
class FlyMotion:
    """Stateful: call step(frame) once per camera frame."""

    kernels: dict
    shape: tuple[int, int] = (48, 48)
    y_scale: float = 1.0  # eye-column y units per pixel row (hex lattice; calibration absorbs it)
    # ASSUMED optics: a fly column spans ~5 deg; the mouth camera's 60 deg over 32 px is ~1.9 deg/px
    px_per_column: float = 2.0  # TUNED (fly_flow.tune, seeds 200-201); optics alone gave ~2.7
    lplc2_grid: int = 2  # LPLC2 receptive fields are ~60 deg: 2 x 2 units over a 60 deg camera
    lpi: bool = False  # wide-field inhibition onto LPLC2
    weber: bool = False  # photoreceptor contrast adaptation
    norm: bool = False  # divisive normalization of flow by local motion energy (direction, not contrast)
    pool: int = 3  # box-pool flow over pool x pool pixels (LPLC2 dendrites pool many columns)
    pref: dict = field(default_factory=dict)  # subtype -> unit vector (x right, y down)
    dsi: dict = field(default_factory=dict)

    def __post_init__(self):
        self.reset()
        if not self.pref:
            self.calibrate()

    def reset(self):
        self.lp_in = None
        self.lp = {}

    # ---- the circuit ----------------------------------------------------------------------
    def _subtypes(self, frame: np.ndarray) -> dict[str, np.ndarray]:
        f = frame.astype(np.float32)
        self.lp_in = f.copy() if self.lp_in is None else self.lp_in + HP_ALPHA * (f - self.lp_in)
        hp = f - self.lp_in
        if self.weber:  # photoreceptor adaptation: contrast relative to local mean light
            hp = hp / (self.lp_in + 0.1)
        ch = {"on": np.maximum(hp, 0), "off": np.maximum(-hp, 0)}
        ch["-on"] = -ch["on"]
        out = {}
        for st, inputs in self.kernels.items():
            total_w = sum(v["w"] for v in inputs.values()) or 1.0
            exc = np.zeros_like(f)  # fast arms: summed drive
            fac = np.zeros_like(f)  # slow arms with net positive effect: multiply (Mi9, Tm9)
            shunt = np.zeros_like(f)  # slow arms with net negative effect: divide (Mi4)
            for it, v in inputs.items():
                if it not in TEMPORAL:
                    continue  # the random control can wire in types with no filter; drop them
                chan, alpha = TEMPORAL[it]
                c = self.px_per_column
                x = sample(ch[chan], v["dx"] * c, v["dy"] * c * self.y_scale)
                key = (st, it)
                prev = self.lp.get(key, x)
                y = prev + alpha * (x - prev)
                self.lp[key] = y
                w = v["sign"] * (v["w"] / total_w) * y  # signed, weighted input
                if alpha >= 1.0:
                    exc += w
                elif chan == "-on":  # inverted channel: sign * (-ON) -> positive when inhibitory
                    (fac if v["sign"] < 0 else shunt).__iadd__(np.abs(w))
                else:
                    (fac if v["sign"] > 0 else shunt).__iadd__(np.abs(w))
            # ASSUMED gain: Groschner 2022 / Borst 2018 three-arm T4 (excitation x facilitation / shunt)
            if COMBINE == "correlate":  # Hassenstein-Reichardt: both arms must coincide
                out[st] = np.maximum(exc, 0) * fac / (1 + GAIN * shunt)
            else:
                out[st] = np.maximum(exc, 0) * (1 + GAIN * fac) / (1 + GAIN * shunt)
        return out

    def step(self, frame: np.ndarray) -> dict:
        r = self._subtypes(frame)
        H, W = frame.shape
        flow = np.zeros((H, W, 2), np.float32)
        energy = np.zeros((H, W), np.float32)
        for i, (st, resp) in enumerate(r.items()):
            flow += resp[..., None] * self.readout[i]
            energy += resp
        if self.pool > 1:
            import cv2

            flow = cv2.blur(flow, (self.pool, self.pool))
            energy = cv2.blur(energy, (self.pool, self.pool))
        if self.norm:
            flow = flow / (energy[..., None] + 1e-3 * (energy.mean() + 1e-12))
        b = BORDER
        flow[:b], flow[-b:], flow[:, :b], flow[:, -b:] = 0, 0, 0, 0
        # LPi: lobula-plate interneurons carry opponent wide-field motion onto LPLC2's arms
        # (Mauss 2015), so whole-view motion (the robot's own bob and sway) is subtracted.
        inner = flow[b:-b, b:-b]
        lp_flow = flow - inner.reshape(-1, 2).mean(0) if self.lpi else flow
        lp_flow[:b], lp_flow[-b:], lp_flow[:, :b], lp_flow[:, -b:] = 0, 0, 0, 0
        loom, side = lplc2(lp_flow, self.lplc2_grid)
        return {"flow": flow, "loom": loom, "side": side}

    # ---- calibration: which way does each subtype prefer? ---------------------------------
    def calibrate(self, period: float | None = None, speed: float | None = None, frames: int = 40):
        """Measure each subtype's direction tuning with drifting gratings, then fit the linear
        readout (subtypes -> horizontal, vertical motion) that the lobula plate's wide-field cells
        perform. A least-squares readout, not unit vectors per subtype: the subtypes are tilted
        and unequal in gain, and summing unit vectors let vertical motion leak into left/right.
        Gratings only (16 directions, 2 speeds) plus full-field flicker that must read as zero.
        The same procedure runs for the shuffled controls."""
        H, W = self.shape
        period = period or 6 * self.px_per_column  # grating matched to the arm spacing
        speed = speed or self.px_per_column / 2
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        names = list(self.kernels)
        b = BORDER

        def mean_resp(stim) -> np.ndarray:
            self.reset()
            acc = np.zeros(len(names))
            for t in range(frames):
                r = self._subtypes(stim(t))
                if t >= frames // 2:
                    acc += [float(r[st][b:-b, b:-b].mean()) for st in names]
            return acc

        dirs = np.deg2rad(np.arange(0, 360, 22.5))
        rows, targets = [], []
        for sp in (speed, 2 * speed):
            for th in dirs:
                u = np.array([np.cos(th), np.sin(th)], np.float32)
                rows.append(mean_resp(lambda t, u=u, sp=sp: 0.5 + 0.5 * np.sin(
                    2 * np.pi * ((xx * u[0] + yy * u[1]) - sp * t) / period)))
                targets.append(u)
        for f in (0.1, 0.25):  # full-field flicker: no motion, must decode to zero
            rows.append(mean_resp(lambda t, f=f: np.full((H, W), 0.5 + 0.4 * np.sin(2 * np.pi * f * t),
                                                        np.float32)))
            targets.append(np.zeros(2, np.float32))
        R, V = np.asarray(rows), np.asarray(targets)
        scale = float(R[:-2].sum(1).mean()) or 1.0  # keep flow in the same units as the responses
        lam = 1e-3 * float((R ** 2).sum(0).mean())  # small ridge: controls can be near-degenerate
        self.readout = np.linalg.solve(R.T @ R + lam * np.eye(len(names)), R.T @ (V * scale))
        for i, st in enumerate(names):  # tuning summary, for reporting only
            Rs = R[: len(dirs), i]
            v = (Rs[:, None] * np.stack([np.cos(dirs), np.sin(dirs)], 1)).sum(0)
            self.dsi[st] = float(np.linalg.norm(v) / (Rs.sum() + 1e-12))
            self.pref[st] = (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)
        self.reset()

def lplc2(flow: np.ndarray, grid: int = 3) -> tuple[float, float]:
    """Max over a grid x grid array of LPLC2 units (plus a central one when grid is even) of the
    4-arm outward-motion AND, and the activity-weighted side: -1 (left edge) .. +1 (right edge)."""
    H, W, _ = flow.shape
    best, units = 0.0, []
    centres = [(cy, cx) for cy in np.linspace(H / (2 * grid), H - H / (2 * grid), grid)
               for cx in np.linspace(W / (2 * grid), W - W / (2 * grid), grid)]
    if grid % 2 == 0:
        centres.append((H / 2, W / 2))  # LPLC2 tile the whole eye: one unit looks straight ahead
    for cy, cx in centres:
        ry, rx = H / grid, W / grid  # arm reach
        y0, y1 = int(max(cy - ry, 0)), int(min(cy + ry, H))
        x0, x1 = int(max(cx - rx, 0)), int(min(cx + rx, W))
        c_y, c_x = int(cy), int(cx)
        arms = (
            -flow[y0:y1, x0:c_x, 0].mean(),  # left half moving left
            flow[y0:y1, c_x:x1, 0].mean(),  # right half moving right
            -flow[y0:c_y, x0:x1, 1].mean(),  # top half moving up
            flow[c_y:y1, x0:x1, 1].mean(),  # bottom half moving down
        )
        a = np.maximum(np.asarray(arms, np.float64), 0)
        v = float(np.prod(a) ** 0.25)
        best = max(best, v)
        units.append((v, float(2 * cx / W - 1)))
    # side: units weighted by how strongly they fire, so a head-on approach (left and right
    # units both firing) reads near 0 instead of snapping to one unit's centre
    total = sum(v for v, _ in units)
    side = sum(v * x for v, x in units) / total if total > 0 else 0.0
    return best, side


# ---- baselines, same interface ----------------------------------------------------------
class FrameDiff:
    """Classic motion trigger: mean absolute frame difference in the busiest grid cell."""

    def __init__(self, grid: int = 3):
        self.grid, self.prev = grid, None

    def reset(self):
        self.prev = None

    def step(self, frame):
        f = frame.astype(np.float32)
        d = np.zeros_like(f) if self.prev is None else np.abs(f - self.prev)
        self.prev = f
        H, W = f.shape
        g = self.grid
        cells = d[: H - H % g, : W - W % g].reshape(g, H // g, g, W // g).mean((1, 3))
        return {"loom": float(cells.max()), "side": _cell_side(cells)}


class DenseFlowDivergence:
    """Engineering baseline: OpenCV Farneback dense flow, max positive divergence per cell."""

    def __init__(self, grid: int = 3):
        self.grid, self.prev = grid, None

    def reset(self):
        self.prev = None

    def step(self, frame):
        import cv2

        f = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        if self.prev is None:
            self.prev = f
            return {"loom": 0.0, "side": 0.0, "flow": np.zeros((*f.shape, 2), np.float32)}
        flow = cv2.calcOpticalFlowFarneback(self.prev, f, None, 0.5, 3, 9, 3, 5, 1.1, 0)
        self.prev = f
        cells = divergence_cells(flow, self.grid)
        return {"loom": float(max(cells.max(), 0.0)), "side": _cell_side(cells), "flow": flow}


def divergence_cells(flow: np.ndarray, grid: int = 3) -> np.ndarray:
    div = np.gradient(flow[..., 0], axis=1) + np.gradient(flow[..., 1], axis=0)
    H, W = div.shape
    g = grid
    return div[: H - H % g, : W - W % g].reshape(g, H // g, g, W // g).mean((1, 3))


def divergence_score(flow: np.ndarray, grid: int = 3) -> float:
    return float(max(divergence_cells(flow, grid).max(), 0.0))


def _cell_side(cells: np.ndarray) -> float:
    g = cells.shape[1]
    col = int(np.unravel_index(np.argmax(cells), cells.shape)[1])
    return float(2 * (col + 0.5) / g - 1)


class TTCForecast:
    """Time to contact from how fast the looming signal grows (the fly's own cue, tau).

    An object approaching at constant speed has angular size ~ 1/TTC, so any signal that
    scales as TTC^-n gives TTC = n / (d ln L / dt). n is ASSUMED 1 until fitted: bench.py fits
    it on the synthetic walks (known TTC) and prints it; pass it here with ``n``.
    """

    def __init__(self, fps: float, n: float = 1.0, frames: int = 4):
        self.fps, self.n, self.k = fps, n, frames
        self.hist: list[float] = []

    def reset(self):
        self.hist = []

    def update(self, loom: float) -> float:
        """Seconds to contact, or inf when the signal is not growing."""
        self.hist = (self.hist + [max(loom, 1e-12)])[-self.k:]
        if len(self.hist) < self.k:
            return float("inf")
        slope = np.polyfit(np.arange(self.k) / self.fps, np.log(self.hist), 1)[0]
        return float(self.n / slope) if slope > 0 else float("inf")
