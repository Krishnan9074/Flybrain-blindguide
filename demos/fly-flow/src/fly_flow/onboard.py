"""fly-onboard: listen to the fly circuit running on the camera board, and speak its alerts.

The XIAO ESP32-S3 on the dog's head runs firmware/xiao-esp32s3/flybrain: camera, the fly
looming circuit and the stop decision are all on the board. It sends only short text lines.
This program receives them (Bluetooth, or the USB cable), says "Stop. Coming from the left"
in the ear on that side (the Mac's current sound output: AirPods when they are connected),
and can pass the stop on to the dog when the board is not wired to it.

    uv run flybrain-bittle ble-run -- uv run fly-onboard                  # Bluetooth, alerts only
    uv run flybrain-bittle ble-run -- uv run fly-onboard --dog --open     # and drive the dog: W A S D in the page
    uv run flybrain-bittle ble-run -- uv run fly-onboard --dog --walk --i-have-space
    uv run fly-onboard --usb                                              # the board on its cable
    uv run fly-onboard --usb --test                                       # make the board fake one stop

With --dog the laptop relays each stop to the Bittle (back off, stand, walk on). When the
board is wired to the dog's RX2/TX2 socket it does that itself and --dog is not needed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import threading
import time

NUS_RX = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"  # we write commands here
NUS_TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"  # the board notifies lines here
PREFIX = "@FF "


def parse(line: str) -> dict | None:
    """One line from the board -> {"kind": ..., ...}, or None if it is not one of ours."""
    line = line.strip()
    if not line.startswith(PREFIX):
        return None
    w = line[len(PREFIX):].split()
    try:
        if w[0] == "stop" and len(w) >= 6:
            ttc = float(w[3])
            return {"kind": "stop", "n": int(w[1]), "side": float(w[2]),
                    "ttc": ttc if ttc > 0 else math.inf, "loom": float(w[4]), "thr": float(w[5])}
        if w[0] == "f" and len(w) >= 6:
            return {"kind": "frame", "loom": float(w[1]), "thr": float(w[2]) or None, "side": float(w[3]),
                    "ms": float(w[4]), "fps": float(w[5])}
        if w[0] == "n" and len(w) >= 48:
            v = [float(x) for x in w[1:48]]
            return {"kind": "net", "ch": v[0:2], "taps": [v[2 + 4 * i:6 + 4 * i] for i in range(8)],
                    "sub": v[34:42], "units": v[42:47]}
        if w[0] == "state" and len(w) >= 2:
            return {"kind": "state", "state": w[1], "thr": float(w[3]) if len(w) >= 4 and w[2] == "thr" else None}
        if w[0] in ("hello", "error"):
            return {"kind": w[0], "text": " ".join(w[1:])}
    except ValueError:
        return None
    return None


class Lines:
    """Bytes in (any chunking), whole lines out."""

    def __init__(self):
        self.buf = b""

    def feed(self, data: bytes) -> list[str]:
        self.buf += data
        *lines, self.buf = self.buf.split(b"\n")
        self.buf = self.buf[-500:]
        return [x.decode("ascii", "replace") for x in lines]


class Listener:
    """What to do with each line: print, speak, move the dog."""

    def __init__(self, a, bot=None):
        from .cli import alert_text

        self.a, self.bot, self.alert_text = a, bot, alert_text
        self.voice = None
        if not a.no_voice:
            from .voice import Voice

            self.voice = Voice()
            self.voice.prerender([(alert_text(s, t), s) for s in (-0.5, 0.0, 0.5) for t in (math.inf, 0.5, 1, 2, 3)])
        self.stops = 0
        self.last_frame = 0.0
        self.seen_frames = 0
        self.changed = 0.0  # when the gait last changed: automatic changes keep MIN_GAIT_S apart
        self.move, self.move_end, self.move_t0 = "", 0.0, 0.0  # the dodge or stop in progress
        self.walk_cal = False  # threshold set again while walking, once
        self.gen = 0  # counts the driver's commands, so a dodge never overrides a newer one
        self.busy_until = 0.0  # stops before this are the dog's own back-off shaking the camera
        self.hub = None  # a FrameHub when the drive page is up
        self.view = {"state": "waiting for the board...", "stops": 0, "alert": "", "gait": "", "loom": 0, "thr": None}
        self.gait = ""  # what the driver last asked for
        self.heard = time.monotonic()  # last sign of life from the drive page
        self.to_board: list[bytes] = []  # commands for the board, sent by the link's own loop

    def show(self, **kw) -> None:
        self.view.update(kw)
        if self.hub:
            self.hub.publish(dict(self.view))

    def drive(self, skill: str, why: str = "") -> None:
        from flybrain_edge.bittle import protocol as P

        if skill == "rest":
            self.bot.submit(P.encode_ascii(P.T_REST), echo="d")
        else:
            self.bot.skill(skill, wait=False)
        print(f"fly-onboard: dog <- {skill}{' (' + why + ')' if why else ''}", flush=True)
        self.gait, self.changed = skill, time.monotonic()
        self.show(gait=skill + (f" ({why})" if why else ""))

    def on_command(self, cmd: dict) -> dict:
        from .collect import GAITS

        self.heard = time.monotonic()
        if cmd.get("cmd") == "ping":
            return {"ok": True}
        if cmd.get("cmd") == "calibrate":
            self.to_board.append(b"C\n")
            return {"ok": True}
        skill = GAITS.get(str(cmd.get("value")))
        if cmd.get("cmd") != "gait" or skill is None:
            return {"ok": False, "error": "unknown command"}
        if self.bot is None:
            return {"ok": False, "error": "no dog connected: start with --dog"}
        self.gen += 1
        self.drive(skill)
        if skill == "wkF" and not self.walk_cal:
            # the threshold was set standing still: set it again with the gait's own shake in view,
            # or every step looks like something approaching and the dog twitches
            self.walk_cal = True
            self.busy_until = time.monotonic() + 9.0
            threading.Timer(1.5, lambda: self.to_board.append(b"C\n")).start()
            print("fly-onboard: first walk: setting the threshold again while walking (8 s)", flush=True)
        return {"ok": True}

    def watchdog(self) -> None:
        """A walking dog stands if the drive page has been silent for 3 s."""
        from .collect import DEADMAN_S, MOVING

        if self.bot and self.hub and self.gait in MOVING and time.monotonic() - self.heard > DEADMAN_S:
            self.drive("up", "page silent")

    def line(self, text: str) -> None:
        m = parse(text)
        if m is None:
            return
        if m["kind"] == "stop":
            now = time.monotonic()
            kind = "up" if abs(m["side"]) <= 0.25 else "wkR" if m["side"] < 0 else "wkL"
            if self.bot is not None and self.gait in WALKING and m["loom"] < WALK_FLOOR:
                return  # the dog's own steps: at the standing threshold they look like approaches
            if now < self.busy_until or m["loom"] < self.a.min_loom:
                if self.move == kind and now < self.move_end:  # still coming: keep doing the same thing
                    self.move_end = min(now + (STOP_S if kind == "up" else DODGE_S), self.move_t0 + MAX_MOVE_S)
                    self.busy_until = self.move_end + SETTLE_S
                return
            walking = self.bot is not None and self.gait in WALKING
            self.busy_until = now + (MAX_MOVE_S + SETTLE_S if walking else 0.0)
            self.stops += 1
            said = self.alert_text(m["side"], m["ttc"])
            print(f"fly-onboard: STOP {m['n']}: {said}  (side {m['side']:+.2f}, loom {m['loom']:.3g} > {m['thr']:.3g})", flush=True)
            if self.voice:
                self.voice.say(said, m["side"])
            self.show(stops=self.stops, alert=said)
            if walking:
                threading.Thread(target=self.react, args=(m["side"],), daemon=True).start()
        elif m["kind"] == "net":
            self.show(net={k: m[k] for k in ("ch", "taps", "sub", "units")})
        elif m["kind"] == "frame":
            self.seen_frames += 1
            self.show(loom=m["loom"], thr=m["thr"], ms=m["ms"], fps=m["fps"],
                      **({"state": "calibrating: keep the view clear"} if m["thr"] is None else {}))
            if time.monotonic() - self.last_frame >= 2.0:
                self.last_frame = time.monotonic()
                thr = "calibrating" if m["thr"] is None else f"thr {m['thr']:.3g}"
                print(f"fly-onboard: loom {m['loom']:.3g}  {thr}  {m['ms']:.1f} ms/frame on the board, {m['fps']:.1f} frames/s", flush=True)
        else:
            print(f"fly-onboard: board says {text.strip()[len(PREFIX):]}", flush=True)
            if m["kind"] == "state":
                self.show(state=m["state"])

    def react(self, side: float) -> None:
        """While walking: something on the left, curve right and walk on; on the right, curve
        left; straight ahead, stand, then walk on. One move at a time, each gait held at least
        MIN_GAIT_S, and a repeat of the same alert lengthens the move instead of restarting it,
        so the dog does not twitch. A key pressed meanwhile wins."""
        gen = self.gen
        kind = "up" if abs(side) <= 0.25 else "wkR" if side < 0 else "wkL"
        try:
            wait = MIN_GAIT_S - (time.monotonic() - self.changed)
            if wait > 0 and kind != "up":  # a stop is never delayed
                time.sleep(wait)
            if self.gen != gen:
                return
            now = time.monotonic()
            self.move, self.move_t0 = kind, now
            self.move_end = now + (STOP_S if kind == "up" else DODGE_S)
            self.busy_until = self.move_end + SETTLE_S
            self.drive(kind, "stopped: straight ahead" if kind == "up" else "dodging")
            while time.monotonic() < self.move_end and self.gen == gen:
                time.sleep(0.05)
            if self.gen == gen:
                self.drive("wkF", "walking on")
        except Exception as e:  # noqa: BLE001
            print(f"fly-onboard: could not move the dog: {e}", file=sys.stderr)
        finally:
            self.move = ""
            self.busy_until = time.monotonic() + SETTLE_S  # let the camera settle


def commands(a) -> list[bytes]:
    out = [b"?\n"]
    if a.rotate is not None:
        out.append(f"R{a.rotate}\n".encode())
    if a.recalibrate or a.dog is not None:  # the dog has just stood up (or walks): what was calm before is not now
        out.append(b"C\n")
    if a.walk and not a.dog:  # the board walks the dog itself (wired); with --dog the laptop does
        out.append(b"W1\n")
    return out


def run_usb(a, listener, stop: threading.Event) -> int:
    on_line = listener.line
    import serial

    from .cameras import find_xiao_ports

    port = a.usb or (find_xiao_ports() or [""])[0]
    if not port:
        print("fly-onboard: no board on USB", file=sys.stderr)
        return 4
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port, 115200, 0.1
    ser.dtr = ser.rts = False
    ser.open()
    print(f"fly-onboard: listening on {port}", flush=True)
    for c in commands(a):
        ser.write(c)
    lines, t0, tested = Lines(), time.monotonic(), not a.test
    while not stop.is_set() and (a.duration is None or time.monotonic() - t0 < a.duration):
        for text in lines.feed(ser.read(4096)):
            on_line(text)
        listener.watchdog()
        while listener.to_board:
            ser.write(listener.to_board.pop(0))
        if not tested and time.monotonic() - t0 > 2.0:
            ser.write(b"T\n")
            tested = True
    ser.close()
    return 0


async def run_ble(a, listener, stop: threading.Event) -> int:
    from bleak import BleakClient, BleakScanner

    on_line = listener.line
    want = (a.name or "flybrain").lower()
    t0, tested, first = time.monotonic(), not a.test, True

    def over() -> bool:
        return stop.is_set() or (a.duration is not None and time.monotonic() - t0 >= a.duration)

    while not over():
        print(f"fly-onboard: looking for a Bluetooth device named {want}*", flush=True)
        listener.show(state="looking for the board...")
        dev = await BleakScanner.find_device_by_filter(
            lambda d, adv: (adv.local_name or d.name or "").lower().startswith(want), timeout=15.0)
        if dev is None:
            if first:
                print("fly-onboard: board not found over Bluetooth: is it powered, and flashed with flybrain?", file=sys.stderr)
                return 4
            continue  # it was there before: keep looking (battery, range)
        lines = Lines()
        try:
            async with BleakClient(dev) as client:
                print(f"fly-onboard: connected to {dev.name}", flush=True)
                await client.start_notify(NUS_TX, lambda _, data, lines=lines: [on_line(x) for x in lines.feed(bytes(data))])
                for c in (commands(a) if first else [b"?\n"]) + ([b"N1\n"] if listener.hub else []):
                    await client.write_gatt_char(NUS_RX, c, response=False)
                first = False
                while not over() and client.is_connected:
                    await asyncio.sleep(0.1)
                    listener.watchdog()
                    while listener.to_board:
                        await client.write_gatt_char(NUS_RX, listener.to_board.pop(0), response=False)
                    if not tested and time.monotonic() - t0 > 2.0:
                        await client.write_gatt_char(NUS_RX, b"T\n", response=False)
                        tested = True
                if client.is_connected and a.walk and not a.dog:
                    await client.write_gatt_char(NUS_RX, b"W0\n", response=False)
        except Exception as e:  # noqa: BLE001 - a dropped link: say so and look again
            print(f"fly-onboard: Bluetooth link to the board: {e}", file=sys.stderr)
        if not over():
            print("fly-onboard: lost the board, reconnecting", flush=True)
            listener.watchdog()
    return 0


WALKING = {"wkF", "wkL", "wkR", "crF"}  # gaits in which the dog dodges by itself
WALK_FLOOR = 1.5e-3  # while the dog walks, weaker alerts are its own gait shaking the camera
STOP_S = 2.5  # how long it stands for something straight ahead before walking on
MIN_GAIT_S = 1.2  # automatic gait changes are at least this far apart
MAX_MOVE_S = 5.0  # a dodge or stop lengthened by repeated alerts ends by then
SETTLE_S = 1.2  # after a move, alerts are ignored this long: the turn itself moves the picture
DODGE_S = 2.0  # how long it curves away before walking on


def wiring(variant: str = "connectome") -> list[dict]:
    """The circuit as the board runs it, for the page: every T4/T5 subtype, the cells that feed it
    (FlyWire weights, as a share of that subtype's input) and the direction it reads out."""
    from .export_c import SHAPE, taps
    from .motion import FlyMotion, load_kernels

    m = FlyMotion(load_kernels(variant), shape=SHAPE)
    names = list(m.kernels)
    return [{"name": st, "readout": [round(float(x), 3) for x in m.readout[names.index(st)]],
             "inputs": [{"cell": it, "w": round(float(w), 3), "arm": ("drive", "facilitate", "shunt")[arm],
                         "chan": ("ON", "OFF", "ON")[chan]} for it, chan, _a, _ix, _iy, _fx, _fy, w, arm in rows]}
            for st, rows in taps(m)]


def voice_off(bot) -> None:
    """The Bittle X listens for spoken commands and is on by default: in a room full of talk
    (and with our own spoken alerts) it runs skills nobody sent, flips included. The setting is
    kept by the dog; `XA~` switches it back on."""
    try:
        bot.send(b"Xa~", echo="X", timeout=3.0)
        print("dog: voice commands switched off", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"dog: could not switch voice commands off: {e}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fly-onboard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usb", nargs="?", const="", default=None, metavar="PORT", help="the board on its USB cable instead of Bluetooth")
    ap.add_argument("--name", default="", help="the board's Bluetooth name (default: the first flybrain-*)")
    ap.add_argument("--dog", nargs="?", const="", default=None, metavar="NAME",
                    help="also connect to the Bittle over Bluetooth and pass each stop on to it")
    ap.add_argument("--walk", action="store_true", help="the dog walks forward between stops")
    ap.add_argument("--i-have-space", action="store_true", help="allow --walk")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=None, help="turn the board's picture clockwise (saved on the board)")
    ap.add_argument("--recalibrate", action="store_true", help="set the stop threshold again now (keep the view clear for 6 s)")
    ap.add_argument("--test", action="store_true", help="ask the board for one pretend stop, to try the alert and the dog")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--min-loom", type=float, default=0.0,
                    help="ignore the board's stops weaker than this (its own floor is 3.0e-4)")
    ap.add_argument("--http-port", type=int, default=8817, help="the page that shows the signal and drives the dog")
    ap.add_argument("--open", action="store_true", help="open that page in the browser")
    ap.add_argument("--no-page", action="store_true")
    ap.add_argument("--lan", action="store_true",
                    help="serve the drive page to the local network too (a phone on the same WiFi); anyone "
                    "on that network can then drive the dog")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.walk and not a.i_have_space:
        print("fly-onboard: --walk moves the legs: clear a metre around the robot and add --i-have-space", file=sys.stderr)
        return 2
    stop = threading.Event()
    code, server = 0, None
    listener = Listener(a, None)

    def find_dog() -> None:
        """Runs beside the page: the dog may be switched on after the program."""
        from flybrain_edge.bittle import Bittle, TransportError, open_transport
        from flybrain_edge.bittle.robot import BittleError

        # by name always: the board advertises the same serial service as the dog, and the kit's
        # nameless search takes whichever of the two it hears louder
        name = a.dog or "Bittle"

        def dog_says(data: bytes, _t: float) -> None:
            """What the dog does that nobody here sent (voice, touch, fall recovery) shows up here."""
            for ln in data.decode("ascii", "replace").replace("\r", "").split("\n"):
                ln = ln.strip()
                if ln and ln not in ("k", "g", "d", "X") and not ln[0].isdigit() and ln[0] not in "-.=@":
                    print(f"fly-onboard: dog says {ln[:80]!r}", flush=True)

        while not stop.is_set():
            bot = Bittle(open_transport(ble=name))
            try:
                bot.connect(boot_timeout=12.0)
                voice_off(bot)
                bot.skill("up", timeout=5.0)
                bot.add_rx_listener(dog_says)
                listener.bot = bot
                listener.gait = "up"
                listener.show(gait="up", dog="connected")
                print("fly-onboard: dog connected", flush=True)
                if a.walk:
                    listener.drive("wkF")
                return
            except (TransportError, BittleError) as e:
                try:
                    bot.close()
                except Exception:  # noqa: BLE001, S110
                    pass
                listener.show(dog=f"waiting for {name}: switch it on")
                print(f"fly-onboard: waiting for the dog {name}: switch it on ({str(e)[:60]})", flush=True)
                stop.wait(3.0)

    if not a.no_page:
        import webbrowser
        from importlib import resources

        from flybrain_demo_api.web import DashboardServer, FrameHub

        listener.hub = FrameHub()
        page = resources.files("fly_flow").joinpath("static/onboard.html").read_bytes()
        page = page.replace(b"/*WIRING*/null", json.dumps(wiring()).encode())
        try:
            server = DashboardServer(listener.hub, listener.on_command, port=a.http_port, page=page,
                                     host="0.0.0.0" if a.lan else "127.0.0.1").start()
            print(f"fly-onboard: drive and watch at {server.url}", flush=True)
            if a.open:
                webbrowser.open(server.url)
        except OSError as e:
            print(f"fly-onboard: no drive page (port {a.http_port}: {e})", file=sys.stderr)
            listener.hub = None
    if a.dog is not None:
        threading.Thread(target=find_dog, daemon=True).start()
    try:
        code = run_usb(a, listener, stop) if a.usb is not None else asyncio.run(run_ble(a, listener, stop))
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if listener.bot:
            listener.bot.close()
        if server:
            server.stop()
    print(f"fly-onboard: done, {listener.stops} stops, {listener.seen_frames} heartbeats")
    return code


if __name__ == "__main__":
    sys.exit(main())
