"""The fly circuit in C (what the camera board runs) against the Python model, and the laptop
side's reading of the board's lines."""

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fly_flow.export_c import render
from fly_flow.onboard import Lines, parse

FIRMWARE = Path(__file__).resolve().parents[3] / "firmware/xiao-esp32s3/flybrain"


def test_the_committed_table_is_the_current_wiring():
    assert (FIRMWARE / "fly_flow_tables.h").read_text() == render("connectome")


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_c_core_matches_python_frame_by_frame(tmp_path):
    import cv2
    from fly_flow.bench import SHAPE, models
    from fly_flow.scene import make_walk

    exe = tmp_path / "host_check"
    subprocess.run(["cc", "-O2", "-o", str(exe), str(FIRMWARE / "host_check.c"), "-lm"], check=True)
    frames, _, _ = make_walk(30, seed=7, quiet_s=3)
    x = np.stack([cv2.resize(f, SHAPE[::-1], interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32)
    model = models()["fly-connectome"]()
    py = np.array([[o["loom"], o["side"]] for o in map(model.step, x)])
    out = subprocess.run([str(exe)], input=x.tobytes(), capture_output=True, check=True).stdout.split()
    c = np.array(out, float).reshape(-1, 2)
    assert len(c) == len(py) and py[:, 0].max() > 1e-6  # something loomed in these frames
    assert np.abs(py[:, 0] - c[:, 0]).max() < 1e-3 * py[:, 0].max()
    strong = py[:, 0] > 1e-3 * py[:, 0].max()
    assert np.abs(py[:, 1] - c[:, 1])[strong].max() < 1e-3


def test_board_lines_are_understood():
    assert parse("@FF stop 3 -0.50 0.82 4.1e-05 2.5e-05") == {
        "kind": "stop", "n": 3, "side": -0.5, "ttc": 0.82, "loom": 4.1e-05, "thr": 2.5e-05}
    assert parse("@FF stop 1 0.00 -1.00 0 2.5e-05")["ttc"] == math.inf  # no forecast
    assert parse("@FF f 1.2e-06 0 0.10 4.2 11.0")["thr"] is None  # still calibrating
    assert parse("@FF state watching thr 2.5e-05") == {"kind": "state", "state": "watching", "thr": 2.5e-05}
    assert parse("boot noise") is None and parse("@FF stop x") is None
    lines = Lines()
    assert lines.feed(b"@FF hel") == [] and lines.feed(b"lo 0.1.0 connectome\n@FF f") == ["@FF hello 0.1.0 connectome"]
