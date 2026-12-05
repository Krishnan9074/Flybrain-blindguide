"""fly-flow: a visual emergency brake. The Bittle walks; the fly's looming pathway
(T4/T5 -> LPLC2, wired from FlyWire) watches the mouth camera and stops it, backing off,
when something comes at it. Things passing by, and the robot's own bobbing, should not.

uv run fly-flow --mock --open                          # synthetic walk, no hardware
uv run fly-flow --mock --brain frame-diff --open       # the same walk, the baseline brain
uv run fly-flow --watch --open                         # real camera, robot not needed
uv run flybrain-bittle ble-run -- uv run fly-flow --ble BittleXX --walk --i-have-space --open

The first --calibrate seconds set the stop threshold (keep the path clear while it walks).
"""

from __future__ import annotations

import argparse
import io
import signal
import sys
import threading
import time
import webbrowser
from importlib import resources

import numpy as np

from flybrain_demo_api import status
from flybrain_demo_api.web import DashboardServer, FrameHub

from .bench import GF_ALPHA, SHAPE, models
from .motion import TTCForecast
from .scene import FPS
from .voice import Voice

BRAINS = tuple(models())
DEFAULT_BRAIN = "fly-connectome"
# Lowest stop threshold per brain family, so a still camera during calibration (output ~0) cannot
# set a threshold any flicker crosses. ~75th percentile of each brain on a real 75 s walking clip.
MOCK_FLOOR = {"fly": 2.0e-5}  # the synthetic walk's own scale (~95th percentile of its calm stretches)
FLOOR = {"fly": 3.0e-4, "frame-diff": 0.13, "farneback-divergence": 0.16}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fly-flow", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    link = ap.add_mutually_exclusive_group()
    link.add_argument("--mock", action="store_true", help="synthetic walk and simulated robot")
    link.add_argument("--port", metavar="PATH", help="robot USB serial device")
    link.add_argument("--ble", nargs="?", const="", default=None, metavar="NAME",
                      help="robot over Bluetooth LE; optional name")
    link.add_argument("--watch", action="store_true", help="real camera only, no robot")
    ap.add_argument("--camera-port", default="", help="Grove Vision AI V2 serial port (default: probe)")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=90,
                    help="turn the mouth camera's image clockwise first (it sits turned; 90 as in dog-follow)")
    ap.add_argument("--mirror", action="store_true",
                    help="flip left/right, for a demo facing the camera (your left = the camera's right)")
    ap.add_argument("--webcam", type=int, default=None, metavar="N",
                    help="use laptop webcam N instead of the mouth camera (for testing)")
    ap.add_argument("--brain", choices=BRAINS, default="fly-connectome")
    ap.add_argument("--calibrate", type=float, default=6.0, help="seconds to set the threshold")
    ap.add_argument("--margin", type=float, default=1.5,
                    help="threshold = margin x the median per-second peak while calibrating")
    ap.add_argument("--threshold", type=float, default=None, help="fixed stop threshold (skips calibration)")
    ap.add_argument("--no-voice", action="store_true",
                    help="do not speak the alerts (they play in the ear the danger is on; AirPods work)")
    ap.add_argument("--ttc-n", type=float, default=15.2,
                    help="exponent for the time-to-contact forecast (fly-flow-bench prints a fitted n)")
    ap.add_argument("--walk", action="store_true", help="walk forward between stops")
    ap.add_argument("--i-have-space", action="store_true", help="allow --walk on a real robot")
    ap.add_argument("--http-port", type=int, default=8815)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--record", metavar="NPZ", help="save every camera frame (full size, gray) for fly-flow-raft")
    return ap


def side_word(side: float) -> str:
    return "left" if side < -0.25 else "right" if side > 0.25 else "ahead"


def alert_text(side: float, ttc: float) -> str:
    """What a blind walker hears. Short: it must finish before the thing arrives."""
    when = "" if not np.isfinite(ttc) or ttc > 5 else (
        ", now" if ttc < 0.7 else f", {ttc:.0f} second" + ("s" if round(ttc) != 1 else ""))
    return f"Stop. {'Coming from the ' + side_word(side) if side_word(side) != 'ahead' else 'Straight ahead'}{when}."


def alert_phrases() -> list[tuple[str, float]]:
    """Every alert the loop can say, to render before the walk starts."""
    return [(alert_text(side, ttc), side) for side in (-1.0, 0.0, 1.0)
            for ttc in (float("inf"), 0.5, 1.0, 2.0, 3.0, 4.0, 5.0)]


def fail(code: int, message: str) -> int:
    print(f"fly-flow: {message}", file=sys.stderr)
    status.failed(message)
    return code


class Frames:
    """Newest grayscale frame at SHAPE from the mouth camera, a webcam, or the synthetic walk."""

    def __init__(self, a, robot_port):
        self.kind, self.i = "", 0
        self.mirror = a.mirror
        if a.mock:
            from .scene import make_walk

            import cv2

            f, self.ttc, _ = make_walk(120, seed=7, quiet_s=a.calibrate + 1)
            self.frames = [cv2.resize(x, SHAPE[::-1], interpolation=cv2.INTER_AREA) for x in f]
            self.kind = "synthetic walk"
        elif a.webcam is not None:
            import cv2

            self.cap = cv2.VideoCapture(a.webcam)
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"webcam {a.webcam} did not open: allow camera access for this terminal app in "
                    "System Settings > Privacy & Security > Camera, then run it again")
            self.kind = f"webcam {a.webcam}"
        else:
            from dog_follow.camera import CMD_SAMPLE, Camera, FrameReader
            from fly_pursuit import usbcam

            port = a.camera_port or usbcam.find_camera_port(skip=[robot_port])
            if not port:
                raise RuntimeError("camera not found: plug its USB-C cable into the laptop, or give --camera-port")
            self.rotate = a.rotate
            self.cam = Camera(port, FrameReader(), CMD_SAMPLE)
            self.cam.start()
            self.last_t = 0.0
            self.kind = f"mouth camera {port}"

    def get(self, stop: threading.Event):
        """Block until the next frame (about 11 a second); None if none comes."""
        import cv2

        if self.kind == "synthetic walk":
            stop.wait(1 / 11)
            x = self.frames[self.i % len(self.frames)]
            self.i += 1
            return x
        if self.kind.startswith("webcam"):
            # pace to the mouth camera's ~11 fps: the circuit's delays are in frames
            while True:
                ok, img = self.cap.read()
                if not ok:
                    return None
                now = time.monotonic()
                if now >= getattr(self, "next_t", 0.0):
                    self.next_t = max(getattr(self, "next_t", now), now - 1 / FPS) + 1 / FPS
                    break
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (240, int(240 * g.shape[0] / g.shape[1])))  # same scale as the mouth camera
        else:
            from PIL import Image

            for _ in range(30):
                jpeg, t = self.cam.reader.latest()
                if jpeg is not None and t != self.last_t:
                    break
                if stop.wait(0.01):
                    return None
            else:
                return None
            self.last_t = t
            img = Image.open(io.BytesIO(jpeg)).convert("L")
            g = np.asarray(img.rotate(-self.rotate, expand=True) if self.rotate else img)
        if self.mirror:
            g = g[:, ::-1].copy()
        self.full = g
        return cv2.resize(g.astype(np.float32) / 255.0, SHAPE[::-1], interpolation=cv2.INTER_AREA)

    def close(self):
        if hasattr(self, "cam"):
            self.cam.stop()
        if hasattr(self, "cap"):
            self.cap.release()


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.walk and not (a.i_have_space or a.mock or a.watch):
        return fail(2, "--walk moves the legs: clear a metre around the robot and add --i-have-space")

    stop = threading.Event()

    def on_signal(*_):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop.set()

    previous = signal.signal(signal.SIGINT, on_signal), signal.signal(signal.SIGTERM, on_signal)

    bot = transport = None
    if not a.watch:
        from flybrain_edge.bittle import Bittle, MockBittle, MockTransport, TransportError, open_transport
        from flybrain_edge.bittle.robot import BittleError

        status.state("connecting")
        transport = MockTransport(MockBittle()) if a.mock else open_transport(port=a.port, ble=a.ble)
        bot = Bittle(transport)
        try:
            bot.connect(boot_timeout=0.5 if a.mock else 12.0)
        except (TransportError, BittleError) as e:
            return fail(4, f"cannot connect to the robot: {e}")
    try:
        frames = Frames(a, a.port)
    except Exception as e:  # noqa: BLE001
        if bot:
            bot.close()
        return fail(4, str(e))

    brain = models()[a.brain]()
    forecast = TTCForecast(FPS, n=a.ttc_n)
    voice = None if a.no_voice else Voice()
    if voice:
        voice.prerender(alert_phrases())
    hub = FrameHub()
    page = resources.files("fly_flow").joinpath("static/index.html").read_bytes()
    try:
        server = DashboardServer(hub, lambda cmd: {"ok": False}, port=a.http_port, page=page).start()
    except OSError as e:
        frames.close()
        if bot:
            bot.close()
        return fail(5, f"dashboard port {a.http_port} unavailable ({e})")
    print(f"fly-flow: {a.brain} on {frames.kind}; dashboard at {server.url}", flush=True)
    if a.open and not a.no_open:
        webbrowser.open(server.url)

    walking = a.walk and bot is not None
    legs_ok = bot is not None and (a.i_have_space or a.mock)  # safety rule 3: gate leg motion
    calm, thr, stops, n = [], None, 0, 0
    state = "calibrating"
    cooldown_until = 0.0
    recorded, rec_t = [], []
    gf = 0.0
    code = 0
    t0 = time.monotonic()
    try:
        status.ready(server.url)
        if bot:
            bot.skill("up", timeout=5.0)
            bot.set_joint(0, 0)  # head straight: the camera looks where the body points
        if walking:
            bot.skill("wkF", wait=False)
        status.state("running")
        while not stop.is_set():
            now = time.monotonic() - t0
            if a.duration is not None and now >= a.duration:
                break
            x = frames.get(stop)
            if a.record and x is not None and hasattr(frames, "full"):
                recorded.append(frames.full)
                rec_t.append(now)
            if x is None:
                status.state("attention", "no images from the camera: check its cable")
                continue
            t_step = time.perf_counter()
            out = brain.step(x)
            gf += GF_ALPHA * (out["loom"] - gf)  # giant-fibre integration, as in the benchmark
            loom, side = gf, out["side"]
            ttc = forecast.update(loom)
            ms = (time.perf_counter() - t_step) * 1e3
            n += 1
            if thr is None and a.threshold is not None:
                thr = a.threshold
                state = "walking" if walking else "watching"
            elif thr is None:
                calm.append(loom)
                if now >= a.calibrate and n > 10:
                    fam = "fly" if a.brain.startswith("fly-") else a.brain.split("/")[0]
                    floor = MOCK_FLOOR.get(fam, 0.0) if a.mock else FLOOR[fam]
                    # skip the first frames (filters settle); never below the brain's floor
                    # median of the per-second peaks: one movement during calibration can't inflate it
                    c = np.asarray(calm[5:])
                    w = max(int(FPS), 1)
                    peaks = [c[i:i + w].max() for i in range(0, max(len(c) - w + 1, 1), w)]
                    thr = max(a.margin * float(np.median(peaks)), floor)
                    state = "walking" if walking else "watching"
            elif loom > thr and now >= cooldown_until:
                stops += 1
                said = alert_text(side, ttc)
                state = f"STOP #{stops}: {said}"
                print(f"fly-flow: stop {stops} at {now:.1f}s, loom {loom:.3g} > {thr:.3g}, "
                      f"side {side:+.2f}, ttc {ttc:.2f}s: {said}", flush=True)
                if voice:
                    voice.say(said, side)  # in the ear the danger is on
                if bot and legs_ok:  # backing off moves the legs: only with --i-have-space
                    bot.skill("bkF", timeout=4.0)  # back off for a moment
                    stop.wait(0.8)
                    bot.skill("up", timeout=5.0)
                    if walking and not stop.is_set():
                        bot.skill("wkF", wait=False)
                brain.reset()
                forecast.reset()
                gf = 0.0
                cooldown_until = now + 2.0
            elif now >= cooldown_until and state.startswith("STOP"):
                state = "walking" if walking else "watching"
            hub.publish({"brain": a.brain, "source": frames.kind, "state": state, "t": round(now, 2),
                         "loom": float(loom), "thr": thr, "side": round(side, 2),
                         "ttc": round(ttc, 2) if np.isfinite(ttc) else None, "stops": stops, "ms": round(ms, 3),
                         "img": (x * 255).astype(np.uint8).tolist()})
    except Exception as e:  # noqa: BLE001
        status.failed(f"error: {e}")
        print(f"fly-flow: error: {e!r}; resting the robot", file=sys.stderr)
        code = 1
    finally:
        if recorded:
            np.savez_compressed(a.record, frames=np.stack(recorded), t=np.asarray(rec_t))
            print(f"fly-flow: saved {len(recorded)} frames to {a.record}", flush=True)
        frames.close()
        if bot:
            bot.close()
        server.stop()
        signal.signal(signal.SIGINT, previous[0])
        signal.signal(signal.SIGTERM, previous[1])
    print(f"fly-flow: done, {stops} stops")
    return code


if __name__ == "__main__":
    sys.exit(main())
