"""Smoke tests on the simulator, plus one check that the circuit sees direction."""

import json
import os
import subprocess
import sys

from fly_flow.cli import main
from fly_flow.flydeck import SPEC


def test_spec_is_valid():
    SPEC.validate()
    assert SPEC.argv("mock", {}, 0)[0] == "--mock"


def test_runs_on_the_simulator():
    assert main(["--mock", "--http-port", "0", "--duration", "3"]) == 0


def test_walk_needs_space_on_a_real_robot():
    assert main(["--port", "/dev/null-robot", "--walk"]) == 2


def test_reports_ready_to_flydeck():
    env = dict(os.environ, FLYDECK_STATUS="1")
    out = subprocess.run(
        [sys.executable, "-m", "fly_flow.cli", "--mock", "--http-port", "0", "--duration", "2"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=True,
    ).stdout
    events = [json.loads(ln[8:])["event"] for ln in out.splitlines() if ln.startswith("FLYDECK ")]
    assert events[:2] == ["state", "ready"] and "running" in out


def test_connectome_kernels_are_direction_selective():
    from fly_flow.motion import FlyMotion, load_kernels

    m = FlyMotion(load_kernels("connectome"), shape=(32, 32))
    # opposite subtypes (a/b, c/d) must prefer roughly opposite directions
    for p in ("T4", "T5"):
        for x, y in (("a", "b"), ("c", "d")):
            if f"{p}{x}" in m.pref and f"{p}{y}" in m.pref:
                assert m.pref[f"{p}{x}"] @ m.pref[f"{p}{y}"] < 0


def test_lead_turns_toward_the_owners_side_and_waits_when_they_fall_behind():
    from types import SimpleNamespace

    from fly_flow.lead import choose, owner_side

    # backward camera: picture right (x > 0) is the dog's left; --flip swaps it
    assert owner_side(60, 60, flip=False) > 0 > owner_side(60, 60, flip=True)
    a = SimpleNamespace(wait_width=0.12, spin_turn=95.0, curve_turn=40.0)
    assert choose(50.0, 0.3, a) == "wkL" and choose(-50.0, 0.3, a) == "wkR"
    assert choose(0.0, 0.3, a) == "wkF"
    assert choose(0.0, 0.05, a) == "up" and choose(None, None, a) == "up"
