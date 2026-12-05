"""Search the circuit's ASSUMED constants on the TUNING walks only (seeds 200-201).

    uv run python -m fly_flow.tune            # prints the ranking, writes tune_results.json

Searched: the slow arms' delay, photoreceptor adaptation, the multiplicative gain, flow pooling
and the eye-column size in pixels. The wiring (kernels) is never touched. The benchmark walks
(seeds 100-107) are not used here; check the winner there with fly-flow-bench before adopting.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

GRID = {
    "slow": (0.25, 0.35, 0.5),
    "hp": (0.2, 0.3, 0.5),
    "gain": (10.0, 20.0, 40.0),
    "pool": (1, 3),
    "ppc": (2.0, 2.7, 3.5),
}
CURRENT = {"slow": 0.35, "hp": 0.3, "gain": 20.0, "pool": 3, "ppc": 5.0 / (60.0 / 32)}
_WALKS = None


def _walks():
    global _WALKS
    if _WALKS is None:
        import cv2

        from .bench import SHAPE
        from .scene import make_walk

        _WALKS = []
        for seed in (200, 201):
            f, ttc, ev = make_walk(180, seed=seed)
            f = np.stack([cv2.resize(x, SHAPE[::-1], interpolation=cv2.INTER_AREA) for x in f])
            _WALKS.append((f, ttc, ev))
    return _WALKS


def evaluate(cfg: dict) -> dict:
    from . import motion as M
    from .bench import SHAPE, integrate, score

    M.TEMPORAL = {k: (c, a if a >= 1 else cfg["slow"]) for k, (c, a) in M.TEMPORAL.items()}
    M.HP_ALPHA, M.GAIN = cfg["hp"], cfg["gain"]
    hits = total = 0
    aucs = []
    for f, ttc, ev in _walks():
        m = M.FlyMotion(M.load_kernels("connectome"), shape=SHAPE, pool=cfg["pool"],
                        px_per_column=cfg["ppc"])
        s = score(integrate(np.array([m.step(x)["loom"] for x in f])), ttc, ev)
        hits, total = hits + s["hits"], total + s["approaches"]
        aucs.append(s["auc"])
    return {**cfg, "auc": round(float(np.mean(aucs)), 3), "hits": hits, "approaches": total}


def main(argv=None) -> int:
    configs = [dict(zip(GRID, v, strict=True)) for v in itertools.product(*GRID.values())]
    configs.append(dict(CURRENT))
    workers = max(1, (os.cpu_count() or 2) - 2)
    results = []
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(evaluate, configs), 1):
            results.append(r)
            if i % 10 == 0:
                print(f"{i}/{len(configs)} done", flush=True)
    results.sort(key=lambda r: (r["auc"], r["hits"]), reverse=True)
    cur = next(r for r in results if r["ppc"] == CURRENT["ppc"] and r["slow"] == CURRENT["slow"]
               and r["hp"] == CURRENT["hp"] and r["gain"] == CURRENT["gain"] and r["pool"] == CURRENT["pool"])
    print("current:", cur)
    for r in results[:8]:
        print(r)
    with open("tune_results.json", "w") as fh:
        json.dump({"current": cur, "ranked": results}, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
