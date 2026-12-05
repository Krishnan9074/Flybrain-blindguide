"""Score every brain on the same synthetic walks: does it stop in time, and only when it should?

    uv run fly-flow-bench                 # 8 walks x 3 minutes (seeds 100-107), writes bench_results.json

Model settings were chosen on separate walks (seeds 200-201), never on these.

For each model, the stop threshold is set so the robot makes at most 1 false stop per minute
of walking with nothing coming at it (crossing objects included). At that threshold:
  hits        approaching objects it stopped for before contact
  ttc_s       median time left before contact when it stopped (more = earlier = better)
  auc         chance that the 1 s before a contact looks more dangerous than a calm 1 s
  side_err    |predicted - true| side of the object at the stop, -1 = left edge .. +1 = right edge
  ttc_err_s   median |forecast - true| time to contact at the stop. The forecast's exponent n
              is fitted on the first walk only and tested on the others (printed as n)
  ms          compute per frame on this laptop (numpy / OpenCV, one core)
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from .motion import DenseFlowDivergence, FlyMotion, FrameDiff, TTCForecast, load_kernels
from .scene import FPS, make_walk

SHAPE = (32, 32)
GRID = 4  # baselines are scored at grid 2 and 4; each keeps its better one
FALSE_PER_MIN = 1.0
GF_ALPHA = 0.5  # giant-fibre style leaky integration of every brain's output (same for all)


def models():
    out = {f"fly-{v}": (lambda v=v: FlyMotion(load_kernels(v), shape=SHAPE))
           for v in ("connectome", "rewired", "random")}
    for g in (2, 4):
        out[f"frame-diff/{g}"] = lambda g=g: FrameDiff(g)
        out[f"farneback-divergence/{g}"] = lambda g=g: DenseFlowDivergence(g)
    return out


def integrate(L, a=GF_ALPHA):
    y, acc = np.zeros_like(L), 0.0
    for i, v in enumerate(L):
        acc += a * (v - acc)
        y[i] = acc
    return y


def score(L, ttc, events, S=None, TAU=None, shape=(48, 48)) -> dict:
    w = int(FPS)
    calm = [L[i:i + w].max() for i in range(0, len(L) - w, w) if np.isinf(ttc[i:i + w]).all()]
    calm = np.sort(np.asarray(calm))
    # threshold: allow FALSE_PER_MIN false stops per minute of calm walking
    allowed = int(len(calm) * FALSE_PER_MIN / 60)
    thr = calm[-allowed - 1] if allowed < len(calm) else 0.0
    hits, ttcs, pos, side_err, tau_pairs = 0, [], [], [], []
    for e in events:
        if e.kind != "approach":
            continue
        end = e.start + int(e.ttc0 * FPS)
        seg = L[e.start:end]
        pos.append(L[max(end - w, e.start):end].max())
        above = np.nonzero(seg > thr)[0]
        if len(above):
            hits += 1
            left = e.ttc0 - above[0] / FPS
            ttcs.append(left)
            i = e.start + above[0]
            if S is not None:
                side_err.append(abs(S[i] - (2 * e.cx / shape[1] - 1)))
            if TAU is not None and np.isfinite(TAU[i]):
                tau_pairs.append((TAU[i], left))
    p, n = np.asarray(pos)[:, None], calm[None, :]
    return {"hits": hits, "approaches": len(pos), "ttc_s": round(float(np.median(ttcs)), 2) if ttcs else 0.0,
            "auc": round(float((p > n).mean() + 0.5 * (p == n).mean()), 3),
            "side_err": side_err, "tau_pairs": tau_pairs}


def run(walks=3, seconds=180.0) -> dict:
    import cv2

    res: dict = {}
    for seed in range(walks):
        f, ttc, ev = make_walk(seconds, seed=100 + seed)
        f = np.stack([cv2.resize(x, SHAPE[::-1], interpolation=cv2.INTER_AREA) for x in f])
        for name, make in models().items():
            m = make()
            t = time.perf_counter()
            outs = [m.step(x) for x in f]
            ms = (time.perf_counter() - t) / len(f) * 1e3
            L = integrate(np.array([o["loom"] for o in outs]))
            S = np.array([o["side"] for o in outs])
            fc = TTCForecast(FPS)
            TAU = np.array([fc.update(v) for v in L])
            s = score(L, ttc, ev, S, TAU)
            r = res.setdefault(name, {"hits": 0, "approaches": 0, "ttc_s": [], "auc": [], "ms": [],
                                      "side_err": [], "tau_by_walk": []})
            r["side_err"] += s["side_err"]
            r["tau_by_walk"].append(s["tau_pairs"])
            r["hits"] += s["hits"]
            r["approaches"] += s["approaches"]
            r["ttc_s"].append(s["ttc_s"])
            r["auc"].append(s["auc"])
            r["ms"].append(ms)
    for r in res.values():
        fit = [true / est for est, true in r["tau_by_walk"][0] if est > 0]
        n = float(np.median(fit)) if fit else 1.0
        test = [abs(n * est - true) for w in r["tau_by_walk"][1:] for est, true in w]
        r["n"] = round(n, 2)
        r["ttc_err_s"] = round(float(np.median(test)), 2) if test else None
        r["side_err"] = round(float(np.mean(r["side_err"])), 2) if r["side_err"] else None
        del r["tau_by_walk"]
        r["ttc_s"] = round(float(np.mean(r["ttc_s"])), 2)
        r["auc"] = round(float(np.mean(r["auc"])), 3)
        r["ms"] = round(float(np.mean(r["ms"])), 3)
    return res


def main(argv=None) -> int:
    walks = int(argv[0]) if argv else 8
    res = run(walks)
    print(f"{'model':22} {'stopped in time':>15} {'ttc left':>9} {'AUC':>6} {'side err':>9} "
          f"{'ttc fcst err':>12} {'n':>5} {'ms/frame':>9}")
    for name, r in res.items():
        print(f"{name:22} {r['hits']:>6}/{r['approaches']:<8} {r['ttc_s']:>8}s {r['auc']:>6} "
              f"{r['side_err']!s:>9} {r['ttc_err_s']!s:>11}s {r['n']:>5} {r['ms']:>9}")
    with open("bench_results.json", "w") as fh:
        json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
