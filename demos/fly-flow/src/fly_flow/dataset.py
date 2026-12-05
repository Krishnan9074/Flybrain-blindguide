"""Read a fly-collect session back.

    from fly_flow.dataset import load_session
    s = load_session("recordings/hallway-20261205-131502")
    s.rows[0]                    # {"i": 0, "t": 0.031, "gait": "wkF", "mark": "", ...}
    img = s.image(0)             # H x W x 3 uint8 RGB, turned upright (meta.json rotate_cw_deg)
    for row, img in s:           # every frame, in order
        ...
    X, y = s.arrays(size=(96, 96), gray=True)   # all frames as one array, and their gaits

Needs only numpy and pillow.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

NUMERIC = {"i": int, "t": float, "unix_time": float, "cam_seq": int, "cam_ms": int, "bytes": int,
           "gait_age_s": float, "yaw_deg": float, "pitch_deg": float, "roll_deg": float}


class Session:
    def __init__(self, path: str | Path):
        self.dir = Path(path)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.rotate = int(self.meta.get("rotate_cw_deg") or 0)
        with open(self.dir / "frames.csv", newline="") as f:
            self.rows = [{k: (NUMERIC[k](v) if v != "" and k in NUMERIC else None if k in NUMERIC else v)
                          for k, v in row.items()} for row in csv.DictReader(f)]
        events = self.dir / "events.csv"
        self.events = list(csv.DictReader(open(events, newline=""))) if events.exists() else []  # noqa: SIM115

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def fps(self) -> float:
        t = [r["t"] for r in self.rows]
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def image(self, i: int, gray: bool = False, size: tuple[int, int] | None = None) -> np.ndarray:
        """Frame ``i`` upright. ``size`` is (width, height)."""
        from PIL import Image

        img = Image.open(self.dir / self.rows[i]["file"]).convert("L" if gray else "RGB")
        if self.rotate:
            img = img.rotate(-self.rotate, expand=True)  # PIL turns counter-clockwise
        if size:
            img = img.resize(size, Image.BILINEAR)
        return np.asarray(img)

    def __iter__(self):
        for i, row in enumerate(self.rows):
            yield row, self.image(i)

    def arrays(self, size: tuple[int, int] | None = None, gray: bool = False):
        """(frames, gaits): frames as one uint8 array, gaits as a list of skill names."""
        return np.stack([self.image(i, gray, size) for i in range(len(self))]), [r["gait"] for r in self.rows]


def load_session(path: str | Path) -> Session:
    return Session(path)


def to_npz(path: str | Path) -> tuple[Path, int]:
    """SESSION/frames.npz with ``frames`` (gray, upright, full size) and ``t``: what
    ``fly-flow --record`` writes and ``python -m fly_flow.raft`` reads."""
    s = load_session(path)
    out = s.dir / "frames.npz"
    np.savez_compressed(out, frames=np.stack([s.image(i, gray=True) for i in range(len(s))]),
                        t=np.asarray([r["t"] for r in s.rows]))
    return out, len(s)
