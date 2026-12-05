"""fly-collect: record what the robot dog sees, with what it was told to do.

Drive the Bittle from the keyboard (or carry it) while every camera frame is saved as the
camera's own JPEG, next to a table that says when it arrived and which gait was running.

    uv run fly-collect --probe                               # is the camera there? how fast?
    uv run fly-collect --name hallway --open                 # camera only: carry the dog
    uv run fly-collect --camera http://192.168.4.1 --open    # the XIAO over its own WiFi
    uv run fly-collect --mock --open                         # no hardware at all
    uv run flybrain-bittle ble-run -- uv run fly-collect --ble BittleXX --i-have-space --open

A session is a folder (default under recordings/, which git ignores):

    recordings/hallway-20261205-131502/
      frames/000000.jpg ...   the camera's JPEGs, untouched (not rotated, not re-encoded);
                              .png for a camera that sends raw gray pixels (also exact)
      frames.csv              one row per frame: time, camera counter, gait, IMU, mark
      events.csv              gait changes, marks, recording on/off, with times
      meta.json               camera, frame size, rotation to apply, robot, totals

Read it back with ``fly_flow.dataset.load_session``; ``fly-collect --to-npz SESSION`` writes
the gray frames ``fly_flow.raft`` scores.

In the dashboard: W A S D walk and turn, Q E spin, C crawl, Space stand, Z rest, R pause or
resume recording, 1-9 drop a mark (say "door", "person ahead") on the frames that follow.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import signal
import sys
import threading
import time
import webbrowser
from datetime import datetime
from importlib import resources
from pathlib import Path

from flybrain_demo_api import status
from flybrain_demo_api.web import DashboardServer, FrameHub

from .cameras import SIZES, CameraError, open_camera

# What a key asks for -> the OpenCat skill. "rest" is the 'd' token, not a skill.
GAITS = {"forward": "wkF", "left": "wkL", "right": "wkR", "back": "bkF", "spin_left": "vtL",
         "spin_right": "vtR", "crawl": "crF", "stand": "up", "rest": "rest"}
MOVING = {"wkF", "wkL", "wkR", "bkF", "vtL", "vtR", "crF"}
DEADMAN_S = 3.0  # a walking robot stands if the dashboard has been silent this long
FRAME_COLUMNS = ("i", "file", "t", "unix_time", "cam_seq", "cam_ms", "bytes", "gait", "gait_age_s",
                 "yaw_deg", "pitch_deg", "roll_deg", "mark")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fly-collect", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    link = ap.add_mutually_exclusive_group()
    link.add_argument("--mock", action="store_true", help="simulated robot (and synthetic camera)")
    link.add_argument("--port", metavar="PATH", help="robot USB serial device")
    link.add_argument("--ble", nargs="?", const="", default=None, metavar="NAME",
                      help="robot over Bluetooth LE; optional name")
    ap.add_argument("--camera", default="auto",
                    help="auto | xiao | grove | webcam | mock | a stream URL (default: auto)")
    ap.add_argument("--camera-port", default="", help="the camera's serial port (default: found)")
    ap.add_argument("--webcam", type=int, default=0, metavar="N", help="which laptop camera, with --camera webcam")
    ap.add_argument("--size", choices=tuple(SIZES), default="", help="XIAO frame size (default: keep, 320x240)")
    ap.add_argument("--quality", type=int, default=None, help="XIAO JPEG quality, 4 (best) to 40")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                    help="how far clockwise to turn the picture so up is up; written to meta.json "
                         "and applied when the session is loaded (the saved JPEGs stay as they came)")
    ap.add_argument("--out", default="recordings", help="folder for sessions")
    ap.add_argument("--name", default="session", help="what this recording is of, e.g. hallway")
    ap.add_argument("--paused", action="store_true", help="start with recording paused (R starts it)")
    ap.add_argument("--imu", action="store_true", help="also record the robot's yaw, pitch and roll")
    ap.add_argument("--i-have-space", action="store_true", help="let the keys move a real robot's legs")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--http-port", type=int, default=8816)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--probe", action="store_true", help="find the camera, time 3 s of frames, save nothing")
    ap.add_argument("--to-npz", metavar="SESSION", help="write SESSION/frames.npz for fly_flow.raft and exit")
    return ap


def fail(code: int, message: str) -> int:
    print(f"fly-collect: {message}", file=sys.stderr)
    status.failed(message)
    return code


def jpeg_size(jpeg: bytes) -> tuple[int, int] | None:
    """(width, height) from a JPEG's frame header (or a PNG's), without decoding it."""
    if jpeg[:4] == b"\x89PNG":
        return int.from_bytes(jpeg[16:20], "big"), int.from_bytes(jpeg[20:24], "big")
    i = 2
    while i + 9 < len(jpeg) and jpeg[i] == 0xFF:
        marker, n = jpeg[i + 1], int.from_bytes(jpeg[i + 2 : i + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(jpeg[i + 7 : i + 9], "big"), int.from_bytes(jpeg[i + 5 : i + 7], "big")
        i += 2 + n
    return None


def probe(cam) -> int:
    t0, n, size, seqs = time.monotonic(), 0, 0, []
    first = None
    while time.monotonic() - t0 < 3.0:
        f = cam.get(0.5)
        if f is None:
            continue
        first = first or f
        n, size = n + 1, size + len(f.jpeg)
        seqs.append(f.seq)
    if not n:
        return fail(4, f"the {cam.kind} camera sent no frames in 3 s ({cam.error or 'no error reported'})")
    lost = (seqs[-1] - seqs[0] + 1 - n) if seqs[0] is not None else 0
    print(f"fly-collect: {cam.kind} camera OK: {jpeg_size(first.jpeg)} px, {n / 3:.1f} frames/s, "
          f"{size / n / 1000:.1f} kB each, {lost} lost; info {json.dumps(cam.info)}")
    return 0


class Session:
    """The folder a recording goes into. Rows are flushed as they are written, so a crash or
    a pulled cable loses nothing already recorded."""

    def __init__(self, out: str, name: str, meta: dict):
        safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in name).strip("-") or "session"
        self.dir = Path(out) / f"{safe}-{datetime.now():%Y%m%d-%H%M%S}"
        (self.dir / "frames").mkdir(parents=True)
        self.meta = meta
        self.n = 0
        self._frames = open(self.dir / "frames.csv", "w", newline="")  # noqa: SIM115 - closed in close()
        self._events = open(self.dir / "events.csv", "w", newline="")  # noqa: SIM115
        self.frames = csv.writer(self._frames)
        self.events = csv.writer(self._events)
        self.frames.writerow(FRAME_COLUMNS)
        self.events.writerow(("t", "unix_time", "kind", "value"))
        self._lock = threading.Lock()
        self.write_meta()

    def write_meta(self) -> None:
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2) + "\n")

    def event(self, t: float, kind: str, value: str = "") -> None:
        with self._lock:  # events also come from the dashboard's thread
            self.events.writerow((f"{t:.3f}", f"{time.time():.3f}", kind, value))
            self._events.flush()

    def frame(self, f, t: float, gait: str, gait_age: float, imu, mark: str) -> None:
        name = f"frames/{self.n:06d}.{f.ext}"
        (self.dir / name).write_bytes(f.jpeg)
        ypr = (f"{imu.yaw_deg:.1f}", f"{imu.pitch_deg:.1f}", f"{imu.roll_deg:.1f}") if imu else ("", "", "")
        wall = time.time() - (time.monotonic() - f.t)  # when it arrived, not when it was written
        self.frames.writerow((self.n, name, f"{t:.4f}", f"{wall:.3f}",
                              "" if f.seq is None else f.seq, "" if f.cam_ms is None else f.cam_ms,
                              len(f.jpeg), gait, f"{gait_age:.2f}", *ypr, mark))
        self._frames.flush()
        self.n += 1

    def close(self, **totals) -> None:
        self.meta.update(totals, frames=self.n)
        self.write_meta()
        self._frames.close()
        self._events.close()


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.to_npz:
        from .dataset import to_npz

        path, n = to_npz(a.to_npz)
        print(f"fly-collect: wrote {n} gray frames to {path}")
        return 0

    stop = threading.Event()

    def on_signal(*_):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop.set()

    in_main = threading.current_thread() is threading.main_thread()  # signals only work there
    previous = (signal.signal(signal.SIGINT, on_signal), signal.signal(signal.SIGTERM, on_signal)) if in_main else None

    # ---- camera first: it is what this is for, and it says quickly if it is missing ----
    status.state("connecting")
    try:
        cam = open_camera(a.camera, port=a.camera_port, size=a.size, quality=a.quality,
                          webcam=a.webcam, mock=a.mock, robot_port=a.port)
        cam.start()
    except CameraError as e:
        return fail(4, str(e))
    if a.probe:
        try:
            return probe(cam)
        finally:
            cam.stop()

    # ---- robot, if one was asked for ---------------------------------------------------
    bot = None
    robot = "mock" if a.mock else f"usb {a.port}" if a.port else "ble " + a.ble if a.ble is not None else ""
    if robot:
        from flybrain_edge.bittle import (
            Bittle,
            MockBittle,
            MockTransport,
            TransportError,
            open_transport,
        )
        from flybrain_edge.bittle import protocol as P
        from flybrain_edge.bittle.robot import BittleError

        transport = MockTransport(MockBittle()) if a.mock else open_transport(port=a.port, ble=a.ble)
        bot = Bittle(transport)
        try:
            bot.connect(boot_timeout=0.5 if a.mock else 12.0)
            if not a.mock:
                from .onboard import voice_off

                voice_off(bot)
        except (TransportError, BittleError) as e:
            cam.stop()
            return fail(4, f"cannot connect to the robot: {e}")
    may_walk = bot is not None and (a.mock or a.i_have_space)

    lock = threading.Lock()
    st = {"gait": "", "gait_t": 0.0, "mark": "", "recording": not a.paused, "heard": time.monotonic(),
          "note": "" if may_walk or bot is None else "keys are off: start again with --i-have-space to drive"}
    t0 = time.monotonic()
    session = Session(a.out, a.name, {
        "name": a.name, "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "camera": cam.kind, "camera_info": cam.info, "rotate_cw_deg": a.rotate,
        "robot": robot or None, "imu": bool(a.imu and bot), "gaits": GAITS,
        "columns": dict(zip(FRAME_COLUMNS, (
            "frame number", "JPEG, relative to this folder", "seconds since the recording began (host clock)",
            "host wall clock, seconds since 1970", "camera's frame counter", "camera's clock, ms since it started",
            "JPEG size", "OpenCat skill last sent ('' = none yet)", "seconds since that skill was sent",
            "robot yaw, + = counter-clockwise from above", "robot pitch", "robot roll",
            "mark set with keys 1-9 (stays until changed or cleared with 0)"), strict=True)),
    })

    def set_gait(skill: str, why: str = "key") -> None:
        if skill == "rest":
            bot.submit(P.encode_ascii(P.T_REST), echo="d")
        else:
            bot.skill(skill, wait=False)
        with lock:
            st["gait"], st["gait_t"] = skill, time.monotonic() - t0
        session.event(time.monotonic() - t0, "gait", f"{skill} ({why})")

    def on_command(cmd: dict) -> dict:
        with lock:
            st["heard"] = time.monotonic()
        kind = cmd.get("cmd")
        if kind == "ping":
            return {"ok": True}
        if kind == "record":
            with lock:
                st["recording"] = bool(cmd.get("on", not st["recording"]))
                on = st["recording"]
            session.event(time.monotonic() - t0, "recording", "on" if on else "off")
            return {"ok": True, "recording": on}
        if kind == "mark":
            mark = str(cmd.get("value", ""))[:40]
            with lock:
                st["mark"] = mark
            session.event(time.monotonic() - t0, "mark", mark)
            return {"ok": True}
        if kind == "gait":
            skill = GAITS.get(str(cmd.get("value")))
            if skill is None:
                return {"ok": False, "error": "unknown gait"}
            if bot is None:
                return {"ok": False, "error": "no robot connected (camera only)"}
            if not may_walk and skill in MOVING:
                return {"ok": False, "error": "start with --i-have-space to move the legs"}
            set_gait(skill)
            return {"ok": True, "gait": skill}
        return {"ok": False, "error": "unknown command"}

    hub = FrameHub()
    page = resources.files("fly_flow").joinpath("static/collect.html").read_bytes()
    try:
        server = DashboardServer(hub, on_command, port=a.http_port, page=page).start()
    except OSError as e:
        cam.stop()
        if bot:
            bot.close()
        session.close(error="dashboard port unavailable")
        return fail(5, f"dashboard port {a.http_port} unavailable ({e})")
    print(f"fly-collect: {cam.kind} camera {json.dumps(cam.info)}; saving to {session.dir}; "
          f"dashboard at {server.url}", flush=True)
    if a.open and not a.no_open:
        webbrowser.open(server.url)

    code, shown, seen, t_fps, fps, last_frame = 0, 0.0, 0, t0, 0.0, t0
    try:
        status.ready(server.url)
        if bot:
            bot.skill("up", timeout=5.0)
            with lock:
                st["gait"], st["gait_t"] = "up", 0.0
            if a.imu:
                bot.poll_imu(10.0)
        status.state("running")
        while cam.get(0.0) is not None:  # pictures taken while the robot stood up: not part of the run
            pass
        t0 = t_fps = last_frame = time.monotonic()  # the recording's clock starts here
        session.event(0.0, "recording", "on" if st["recording"] else "off")
        while not stop.is_set():
            now = time.monotonic()
            if a.duration is not None and now - t0 >= a.duration:
                break
            with lock:
                gait, gait_t, mark, recording, heard = (st[k] for k in ("gait", "gait_t", "mark", "recording", "heard"))
            if bot and gait in MOVING and not a.mock and now - heard > DEADMAN_S:
                set_gait("up", "dashboard silent")  # the page closed or froze: do not walk on blind
            f = cam.get(0.25)
            if f is None:
                if cam.error:
                    raise CameraError(cam.error)
                if now - last_frame > 2.0:
                    status.state("attention", "no images from the camera: check its cable")
                    hub.publish({"state": "no images from the camera", "n": session.n, "dir": str(session.dir),
                                 "recording": recording, "gait": gait, "robot": robot, "note": st["note"]})
                continue
            last_frame, seen = f.t, seen + 1
            t = f.t - t0
            if recording:
                session.frame(f, t, gait, t - gait_t if gait else 0.0, bot.latest_sample() if a.imu and bot else None, mark)
            if now - t_fps >= 1.0:
                fps, seen, t_fps = seen / (now - t_fps), 0, now
            if now - shown >= 0.08:  # the page gets about 12 pictures a second; disk gets them all
                shown = now
                hub.publish({"state": "recording" if recording else "paused", "n": session.n, "t": round(t, 1),
                             "fps": round(fps, 1), "kb": round(len(f.jpeg) / 1000, 1), "gait": gait, "mark": mark,
                             "recording": recording, "camera": cam.kind, "robot": robot, "can_drive": may_walk,
                             "rotate": a.rotate, "dropped": cam.dropped, "dir": str(session.dir),
                             "note": st["note"], "mime": "image/png" if f.ext == "png" else "image/jpeg",
                             "img": base64.b64encode(f.jpeg).decode()})
    except Exception as e:  # noqa: BLE001
        status.failed(f"error: {e}")
        print(f"fly-collect: error: {e}; resting the robot", file=sys.stderr)
        code = 1
    finally:
        cam.stop()
        if bot:
            bot.close()
        server.stop()
        session.close(seconds=round(time.monotonic() - t0, 1), frames_lost_in_queue=cam.dropped)
        if previous:
            signal.signal(signal.SIGINT, previous[0])
            signal.signal(signal.SIGTERM, previous[1])
    print(f"fly-collect: saved {session.n} frames to {session.dir}")
    return code


if __name__ == "__main__":
    sys.exit(main())
