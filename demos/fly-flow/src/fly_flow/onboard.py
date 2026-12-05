"""fly-onboard: listen to the fly circuit running on the camera board, and speak its alerts.

The XIAO ESP32-S3 on the dog's head runs firmware/xiao-esp32s3/flybrain: camera, the fly
looming circuit and the stop decision are all on the board. It sends only short text lines.
This program receives them (Bluetooth, or the USB cable), says "Stop. Coming from the left"
in the ear on that side (the Mac's current sound output: AirPods when they are connected),
and can pass the stop on to the dog when the board is not wired to it.

    uv run flybrain-bittle ble-run -- uv run fly-onboard                  # Bluetooth, alerts only
    uv run flybrain-bittle ble-run -- uv run fly-onboard --dog            # and move the dog (Bluetooth)
    uv run flybrain-bittle ble-run -- uv run fly-onboard --dog --walk --i-have-space
    uv run fly-onboard --usb                                              # the board on its cable
    uv run fly-onboard --usb --test                                       # make the board fake one stop

With --dog the laptop relays each stop to the Bittle (back off, stand, walk on). When the
board is wired to the dog's RX2/TX2 socket it does that itself and --dog is not needed.
"""

from __future__ import annotations

import argparse
import asyncio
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

    def line(self, text: str) -> None:
        m = parse(text)
        if m is None:
            return
        if m["kind"] == "stop":
            self.stops += 1
            said = self.alert_text(m["side"], m["ttc"])
            print(f"fly-onboard: STOP {m['n']}: {said}  (side {m['side']:+.2f}, loom {m['loom']:.3g} > {m['thr']:.3g})", flush=True)
            if self.voice:
                self.voice.say(said, m["side"])
            if self.bot:
                threading.Thread(target=self.back_off, daemon=True).start()
        elif m["kind"] == "frame":
            self.seen_frames += 1
            if time.monotonic() - self.last_frame >= 2.0:
                self.last_frame = time.monotonic()
                thr = "calibrating" if m["thr"] is None else f"thr {m['thr']:.3g}"
                print(f"fly-onboard: loom {m['loom']:.3g}  {thr}  {m['ms']:.1f} ms/frame on the board, {m['fps']:.1f} frames/s", flush=True)
        else:
            print(f"fly-onboard: board says {text.strip()[len(PREFIX):]}", flush=True)

    def back_off(self) -> None:
        try:
            self.bot.skill("bkF", timeout=4.0)
            time.sleep(0.8)
            self.bot.skill("up", timeout=5.0)
            if self.a.walk:
                self.bot.skill("wkF", wait=False)
        except Exception as e:  # noqa: BLE001
            print(f"fly-onboard: could not move the dog: {e}", file=sys.stderr)


def commands(a) -> list[bytes]:
    out = [b"?\n"]
    if a.rotate is not None:
        out.append(f"R{a.rotate}\n".encode())
    if a.recalibrate or a.dog is not None:  # the dog has just stood up (or walks): what was calm before is not now
        out.append(b"C\n")
    if a.walk and not a.dog:  # the board walks the dog itself (wired); with --dog the laptop does
        out.append(b"W1\n")
    return out


def run_usb(a, on_line, stop: threading.Event) -> int:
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
        if not tested and time.monotonic() - t0 > 2.0:
            ser.write(b"T\n")
            tested = True
    ser.close()
    return 0


async def run_ble(a, on_line, stop: threading.Event) -> int:
    from bleak import BleakClient, BleakScanner

    want = (a.name or "flybrain").lower()
    print(f"fly-onboard: looking for a Bluetooth device named {want}*", flush=True)
    dev = await BleakScanner.find_device_by_filter(
        lambda d, adv: (adv.local_name or d.name or "").lower().startswith(want), timeout=15.0)
    if dev is None:
        print("fly-onboard: board not found over Bluetooth: is it powered, and flashed with flybrain?", file=sys.stderr)
        return 4
    lines = Lines()
    async with BleakClient(dev) as client:
        print(f"fly-onboard: connected to {dev.name}", flush=True)
        await client.start_notify(NUS_TX, lambda _, data: [on_line(x) for x in lines.feed(bytes(data))])
        for c in commands(a):
            await client.write_gatt_char(NUS_RX, c, response=False)
        t0, tested = time.monotonic(), not a.test
        while not stop.is_set() and client.is_connected and (a.duration is None or time.monotonic() - t0 < a.duration):
            await asyncio.sleep(0.1)
            if not tested and time.monotonic() - t0 > 2.0:
                await client.write_gatt_char(NUS_RX, b"T\n", response=False)
                tested = True
        if client.is_connected and a.walk and not a.dog:
            await client.write_gatt_char(NUS_RX, b"W0\n", response=False)
    return 0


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
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.walk and not a.i_have_space:
        print("fly-onboard: --walk moves the legs: clear a metre around the robot and add --i-have-space", file=sys.stderr)
        return 2
    bot = None
    if a.dog is not None:
        from flybrain_edge.bittle import Bittle, TransportError, open_transport
        from flybrain_edge.bittle.robot import BittleError

        # by name always: the board advertises the same serial service as the dog, and the kit's
        # nameless search takes whichever of the two it hears louder
        bot = Bittle(open_transport(ble=a.dog or "Bittle"))
        try:
            bot.connect(boot_timeout=12.0)
            bot.skill("up", timeout=5.0)
            if a.walk:
                bot.skill("wkF", wait=False)
        except (TransportError, BittleError) as e:
            print(f"fly-onboard: cannot connect to the dog: {e}", file=sys.stderr)
            return 4
        print("fly-onboard: dog connected", flush=True)
    listener = Listener(a, bot)
    stop = threading.Event()
    code = 0
    try:
        code = run_usb(a, listener.line, stop) if a.usb is not None else asyncio.run(run_ble(a, listener.line, stop))
    except KeyboardInterrupt:
        pass
    finally:
        if bot:
            bot.close()
    print(f"fly-onboard: done, {listener.stops} stops, {listener.seen_frames} heartbeats")
    return code


if __name__ == "__main__":
    sys.exit(main())
