"""The ruler: RAFT optical flow labels a real recording, then every brain is scored against it.

    uv run fly-flow --watch --record walk1.npz              # or on the walking robot
    uv run --with torch --with torchvision python -m fly_flow.raft walk1.npz [more.npz ...]

RAFT (Teed & Deng 2020, torchvision raft_small) gives dense flow between consecutive frames
at 240 px. Its largest positive divergence in any of the grid cells gives a time to contact,
TTC = 2 / (divergence x fps); frames with TTC < DANGER_S are "something is coming". RAFT is
the reference only: far too heavy for the robot. Each brain then runs on the same frames at
32 x 32 and is scored as in bench.py (1 s windows, threshold at 1 false stop per minute).
"""

from __future__ import annotations

import sys
import time

import numpy as np

from .bench import GRID, SHAPE, models
from .motion import divergence_score

DANGER_S = 1.0


def raft_ttc(frames: np.ndarray, fps: float):
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    w = Raft_Small_Weights.DEFAULT
    net = raft_small(weights=w).eval()
    tf = w.transforms()
    ttc = np.full(len(frames), np.inf)
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(1, len(frames)):
            a = torch.from_numpy(np.repeat(frames[i - 1][None, None], 3, 1)).float() / 255
            b = torch.from_numpy(np.repeat(frames[i][None, None], 3, 1)).float() / 255
            a = torch.nn.functional.interpolate(a, size=(240, 240), mode="bilinear")
            b = torch.nn.functional.interpolate(b, size=(240, 240), mode="bilinear")
            a, b = tf(a, b)
            flow = net(a, b)[-1][0].permute(1, 2, 0).numpy()
            div = divergence_score(flow, GRID)  # per frame, in 240-px units
            ttc[i] = 2.0 / (div * fps) if div > 0 else np.inf
    ms = (time.perf_counter() - t0) / max(len(frames) - 1, 1) * 1e3
    return ttc, ms


def score_windows(L, danger, fps):
    w = max(int(fps), 1)
    pos, neg = [], []
    for i in range(0, len(L) - w, w):
        (pos if danger[i:i + w].any() else neg).append(L[i:i + w].max())
    pos, neg = np.asarray(pos), np.sort(np.asarray(neg))
    if not len(pos) or not len(neg):
        return {"auc": None, "hits": 0, "windows": int(len(pos))}
    allowed = int(len(neg) * (w / fps) / 60)
    thr = neg[-allowed - 1] if allowed < len(neg) else 0.0
    p, n = pos[:, None], neg[None, :]
    return {"auc": round(float((p > n).mean() + 0.5 * (p == n).mean()), 3),
            "hits": int((pos > thr).sum()), "windows": int(len(pos))}


def main(argv=None) -> int:
    import cv2

    paths = argv if argv is not None else sys.argv[1:]
    for path in paths:
        d = np.load(path)
        frames, t = d["frames"], d["t"]
        fps = (len(t) - 1) / (t[-1] - t[0])
        ttc, raft_ms = raft_ttc(frames, fps)
        danger = ttc < DANGER_S
        small = np.stack([cv2.resize(f.astype(np.float32) / 255, SHAPE[::-1], interpolation=cv2.INTER_AREA)
                          for f in frames])
        print(f"\n{path}: {len(frames)} frames at {fps:.1f} fps, {danger.mean():.0%} frames with RAFT TTC < "
              f"{DANGER_S} s; RAFT {raft_ms:.0f} ms/frame")
        print(f"{'model':24} {'AUC':>6} {'danger windows caught':>22} {'ms/frame':>9} {'x cheaper than RAFT':>20}")
        for name, make in models().items():
            m = make()
            t0 = time.perf_counter()
            L = np.array([m.step(x)["loom"] for x in small])
            ms = (time.perf_counter() - t0) / len(small) * 1e3
            s = score_windows(L, danger, fps)
            print(f"{name:24} {s['auc']!s:>6} {s['hits']:>11}/{s['windows']:<10} {ms:>9.3f} {raft_ms / ms:>20.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
