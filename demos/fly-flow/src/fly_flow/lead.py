"""fly-lead: the dog walks ahead of its owner, the way the owner is walking.

The Petoi Intelligent Vision Sensor is mounted on the dog's back, looking BACKWARD at the owner.
The robot's stock camera module reports the owner's box (x from the image centre, width).
The fly's small-object pursuit circuit (LC10a -> AOTU019/AOTU025 -> DNa02, 265 neurons from
FlyWire; the same one fly-pursuit and dog-follow use) turns "the owner is behind my left" into
"turn left": as the owner veers, the dog curves the same way and stays in front of them.
The owner's box size says how far behind they are: too small (fallen behind) or not seen, the
dog stands and waits and says so.

    uv run fly-lead --mock --open                      # a simulated owner walking and veering
    uv run fly-lead --port /dev/cu.usbmodem1101        # real robot over USB, legs still (watch)
    uv run fly-lead --port /dev/cu.usbmodem1101 --walk --i-have-space

ASSUMED, check on the robot: the camera's x grows toward the dog's LEFT when it faces backward
(the mirror of the mouth camera). If the dog turns away from the owner, use --flip.
Safety (packages/flybrain-edge/NOTES.md): the camera is started with its own reaction OFF
(XCr~), and switched off (Xc~) at every exit. First runs on the floor, over USB.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import threading
import time

from dog_follow.steer import BRAINS, Legs, Smoother, make_brain
from dog_follow.vision import Sighting

from .voice import Voice

FRAME_PX = 240


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fly-lead", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    link = ap.add_mutually_exclusive_group()
    link.add_argument("--mock", action="store_true", help="simulated robot and owner")
    link.add_argument("--port", metavar="PATH", help="robot USB serial device")
    link.add_argument("--ble", nargs="?", const="", default=None, metavar="NAME")
    ap.add_argument("--brain", choices=BRAINS, default="connectome")
    ap.add_argument("--fov", type=float, default=60.0, help="camera field of view, degrees (ASSUMED)")
    ap.add_argument("--flip", action="store_true", help="the camera's x grows to the dog's right")
    ap.add_argument("--wait-width", type=float, default=0.12,
                    help="owner narrower than this share of the picture = fallen behind: wait")
    ap.add_argument("--lost-s", type=float, default=1.5, help="owner unseen this long: wait")
    ap.add_argument("--spin-turn", type=float, default=95.0, help="deg/s: turn in place above this")
    ap.add_argument("--curve-turn", type=float, default=40.0, help="deg/s: walk in a curve above this")
    ap.add_argument("--smooth-s", type=float, default=0.6, help="average the owner's side over this")
    ap.add_argument("--min-gait-s", type=float, default=1.2, help="let a gait run at least this long")
    ap.add_argument("--walk", action="store_true", help="the legs walk (else: watch and speak only)")
    ap.add_argument("--i-have-space", action="store_true", help="allow --walk on a real robot")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--duration", type=float, default=None)
    return ap


def owner_side(x_from_centre: float, fov_deg: float, flip: bool) -> float:
    """Radians, + = the owner is behind the dog's LEFT. A backward camera sees the dog's left on
    the right of its picture, so x > 0 (picture right) is the dog's left; --flip swaps it."""
    s = float(x_from_centre) / FRAME_PX * math.radians(fov_deg)
    return -s if flip else s


def choose(turn_deg_s: float | None, width: float | None, a) -> str:
    """Gait for the dog walking ahead. Waits when the owner is missing or has fallen behind."""
    if turn_deg_s is None or width is None or width < a.wait_width:
        return "up"
    if abs(turn_deg_s) >= a.spin_turn:
        return "vtL" if turn_deg_s > 0 else "vtR"
    if abs(turn_deg_s) >= a.curve_turn:
        return "wkL" if turn_deg_s > 0 else "wkR"
    return "wkF"


SAY = {"up": "Waiting for you.", "vtL": "Turning left.", "vtR": "Turning right.",
       "wkL": "Bearing left.", "wkR": "Bearing right.", "wkF": "Straight on."}
SIDE = {"vtL": -1.0, "wkL": -1.0, "vtR": 1.0, "wkR": 1.0}


class MockOwner:
    """An owner walking behind the dog who veers left, then right, then falls behind."""

    def __init__(self, reader):
        self.reader, self.t0 = reader, time.monotonic()

    def tick(self) -> None:
        t = time.monotonic() - self.t0
        x = 70 * math.sin(2 * math.pi * t / 16)  # veers to one side and back
        w = 60 if (t % 30) < 24 else 18  # every 30 s they fall behind for 6 s
        self.reader.record(time.monotonic(), x, 0.0, w, int(w * 1.6), x / FRAME_PX)


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.walk and not (a.i_have_space or a.mock):
        print("fly-lead: --walk moves the legs: clear 2 m ahead and add --i-have-space", file=sys.stderr)
        return 2
    from fly_pursuit.camera import CameraReader

    stop = threading.Event()

    def on_signal(*_):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        stop.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    reader = CameraReader(fov_deg=a.fov)
    bot = None
    owner = None
    if a.mock:
        owner = MockOwner(reader)
    else:
        from flybrain_edge.bittle import open_transport
        from fly_pursuit.robot import HeadConfig, RestartingTransport, connect, start_camera

        cfg = HeadConfig(camera_fov_deg=a.fov)
        transport = open_transport(port=a.port, ble=a.ble)
        if a.port:  # the firmware starts its camera once per power-on: fresh boot over USB
            transport = RestartingTransport(transport)
        bot = connect(transport, cfg, reader=reader)
        err, notes = start_camera(bot, cfg)  # XCr~: camera on, its own reaction OFF
        for n in notes:
            print(f"fly-lead: {n}", flush=True)
        if err:
            _shutdown(bot)
            print(f"fly-lead: {err}", file=sys.stderr)
            return 4

    brain = make_brain(a.brain)
    smooth = Smoother(a.smooth_s)
    legs = Legs(bot if a.walk else None, a.min_gait_s)
    voice = None if a.no_voice else Voice()
    if voice:
        voice.prerender([(t, SIDE.get(g, 0.0)) for g, t in SAY.items()])
    print(f"fly-lead: brain {a.brain}, {'walking' if a.walk else 'watching (legs still)'}", flush=True)
    t0 = last = time.monotonic()
    said = None
    try:
        if bot and a.walk:
            bot.skill("up", timeout=5.0)
        while not stop.is_set():
            now = time.monotonic()
            if a.duration is not None and now - t0 >= a.duration:
                break
            if owner:
                owner.tick()
            dt, last = now - last, now
            ln = reader.last
            seen = ln is not None and ln.bearing is not None and now - ln.t < a.lost_s
            if seen:
                s = smooth.add(Sighting(math.degrees(owner_side(ln.x, a.fov, a.flip)), ln.width / FRAME_PX, 0), dt)
                turn = math.degrees(brain.step(math.radians(s.bearing_deg), dt).turn)
                gait = choose(turn, s.width_frac, a)
            else:
                smooth.reset()
                brain.reset()
                turn, gait, s = None, "up", None
            legs.want(gait, now)
            if gait != said and (gait == "up" or legs.current == gait):
                said = gait
                msg = SAY[gait] if (seen or gait != "up") else "I can't see you. Waiting."
                print(f"fly-lead: {now - t0:5.1f}s  owner {'%+.0f deg' % s.bearing_deg if s else 'not seen'}"
                      f"{', width %.2f' % s.width_frac if s else ''}  turn {turn if turn is None else round(turn)}"
                      f"  -> {gait}: {msg}", flush=True)
                if voice:
                    voice.say(msg, SIDE.get(gait, 0.0))
            stop.wait(0.1)
    finally:
        if bot:
            _shutdown(bot)
    return 0


def _shutdown(bot) -> None:
    """Camera off (Xc~), voice back on (XA~), IMU updates on (gU), then rest: every exit."""
    from fly_pursuit.robot import X_TIMEOUT_S, x_cmd

    for code in ("c", "A"):
        try:
            bot.send(x_cmd(code), echo="X", timeout=X_TIMEOUT_S)
        except Exception:  # noqa: BLE001, S110 - best effort; rest still follows
            pass
    try:
        bot.send(b"gU\n", echo=None, timeout=1.0)
    except Exception:  # noqa: BLE001, S110
        pass
    bot.close()


if __name__ == "__main__":
    sys.exit(main())
