"""A synthetic walk with known answers: the camera of a walking Bittle, and things coming at it.

Ego-motion (ASSUMED from the Bittle X walk at ~11 camera frames/s): vertical bob +-2.5 px at
~2 Hz, yaw sway +-1.5 px, slow forward zoom. Events:
  approach  a textured object grows as r0 * d0 / (d0 - v t) until contact (known time-to-contact)
  cross     an object of the same size slides across the view at a constant distance
Every frame is labelled with the time-to-contact of the nearest approaching object (inf if none).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FPS = 11.0


def _texture(rng, n=256, blur=5):
    import cv2

    t = rng.random((n, n)).astype(np.float32)
    t = cv2.GaussianBlur(t, (0, 0), blur)
    return (t - t.min()) / (t.max() - t.min() + 1e-9)


@dataclass
class Event:
    kind: str  # "approach" | "cross"
    start: int  # frame
    cx: float
    cy: float
    ttc0: float = 2.0  # seconds to contact at start (approach)
    vx: float = 1.5  # px/frame (cross)
    r: float = 8.0  # px (cross)


def make_walk(seconds=180.0, shape=(48, 48), seed=0, n_approach=16, n_cross=16, bob=2.5, sway=1.5,
              quiet_s=1.0):
    """Returns frames (T,H,W) float32 in [0,1], ttc (T,) seconds (inf = nothing coming), events."""
    import cv2

    rng = np.random.default_rng(seed)
    H, W = shape
    T = int(seconds * FPS)
    bg, obj_tex = _texture(rng, 256, 1.5), _texture(rng, 128, 2)
    starts = rng.permutation(np.arange(int(quiet_s * FPS), T - int(4 * FPS), int(5 * FPS)))
    events = []
    for i, s in enumerate(starts[: n_approach + n_cross]):
        kind = "approach" if i < n_approach else "cross"
        events.append(Event(kind, int(s), rng.uniform(0.3, 0.7) * W, rng.uniform(0.3, 0.7) * H,
                            ttc0=rng.uniform(1.5, 3.0), vx=rng.choice([-1, 1]) * rng.uniform(1, 3),
                            r=rng.uniform(5, 14)))
    frames = np.zeros((T, H, W), np.float32)
    ttc = np.full(T, np.inf)
    phase = rng.uniform(0, 2 * np.pi)
    for t in range(T):
        # ego-motion: zoom about the centre plus bob and sway
        s = 1.0 + 0.002 * t / FPS
        ox = sway * np.sin(2 * np.pi * 1.0 * t / FPS + phase)
        oy = bob * np.sin(2 * np.pi * 2.0 * t / FPS)
        k = 2.0 / s  # texture pixels per image pixel; shrinks as we walk forward (zoom in)
        M = np.float32([[k, 0, 128 - (W / 2 - ox) * k], [0, k, 128 - (H / 2 - oy) * k]])
        img = cv2.warpAffine(bg, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT)
        for e in events:
            k = t - e.start
            if k < 0:
                continue
            if e.kind == "approach":
                left = e.ttc0 - k / FPS
                if left <= 0.05:
                    continue
                r = 3.0 * e.ttc0 / left  # angular size ~ 1/distance
                cx, cy = e.cx, e.cy
                ttc[t] = min(ttc[t], left)
            else:
                if k > 4 * FPS:
                    continue
                r, cx, cy = e.r, e.cx + e.vx * k - e.vx * 2 * FPS, e.cy
            if r > 1.5 * max(H, W):
                continue
            yy, xx = np.mgrid[0:H, 0:W]
            m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
            if m.any():
                # object texture is fixed to the object, scaled with it
                u = ((xx - cx) / r * 40 + 64).clip(0, 127).astype(int)
                v = ((yy - cy) / r * 40 + 64).clip(0, 127).astype(int)
                img = np.where(m, 0.15 + 0.7 * obj_tex[v, u], img)
        frames[t] = img
    return frames, ttc, events
