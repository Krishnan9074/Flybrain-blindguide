"""Camera sources for fly-collect. Each one hands over JPEGs as they arrive:

    xiao     XIAO ESP32-S3 Sense on its USB cable. Two firmwares are understood, and told apart
             by listening: fly_cam_stream (48 x 48 gray, raw, about 47 a second; saved as PNG,
             which loses nothing) and firmware/xiao-esp32s3/flycam (colour JPEG up to 640 x 480)
    http     an MJPEG stream (flycam's WiFi: http://192.168.4.1, or any ESP32 CameraWebServer)
    grove    the Bittle's Grove Vision AI V2 on its own USB cable (240 x 240, about 11 a second)
    webcam   a laptop camera (for trying things out)
    mock     the synthetic walk of the benchmark (no hardware)

A source runs a reader thread and queues ``Frame``s; ``get(timeout)`` returns the next one or
None. Frames are the camera's own JPEG bytes: nothing is re-encoded on the way to disk (the
webcam and mock sources have no JPEG of their own, so they encode once; raw gray frames are
stored as PNG).
"""

from __future__ import annotations

import json
import queue
import struct
import threading
import time
import urllib.request
from dataclasses import dataclass

XIAO_VID = 0x303A  # Espressif: the ESP32-S3's built-in USB serial
MAGIC = b"FCAM"
HEADER = struct.Struct("<4sIII")  # magic, sequence, milliseconds since boot, JPEG length
MAX_JPEG = 2_000_000
GRAY_MAGIC = b"\xaa\x55\xa5\x5a"  # fly_cam_stream: magic, u16 width, u16 height, u32 frame, u32 micros, pixels
GRAY_HEADER = struct.Struct("<4sHHII")
SIZES = {"160x120": 0, "240x240": 1, "320x240": 2, "640x480": 3}


@dataclass
class Frame:
    jpeg: bytes
    t: float  # host time.monotonic() when the frame was complete
    seq: int | None = None  # the camera's own frame counter (gaps = frames lost on the way)
    cam_ms: int | None = None  # the camera's clock, milliseconds since it started
    ext: str = "jpg"  # what ``jpeg`` really holds: "jpg", or "png" for raw gray frames


class CameraError(RuntimeError):
    pass


class Source:
    kind = "camera"

    def __init__(self):
        self.info: dict = {}
        self.q: queue.Queue[Frame] = queue.Queue(maxsize=120)
        self.error: str | None = None
        self.dropped = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._guard, name=f"camera-{self.kind}", daemon=True)
        self._thread.start()

    def _guard(self) -> None:
        try:
            self._run()
        except Exception as e:  # noqa: BLE001 - cable out, stream closed: say so, do not crash
            if not self._stop.is_set():
                self.error = f"{type(e).__name__}: {e}"

    def _run(self) -> None:
        raise NotImplementedError

    def _put(self, frame: Frame) -> None:
        try:
            self.q.put_nowait(frame)
        except queue.Full:  # the recorder fell behind: lose the oldest, keep the newest
            self.dropped += 1
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            self.q.put_nowait(frame)

    def get(self, timeout: float = 0.5) -> Frame | None:
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(1.5)


# ---- XIAO ESP32-S3 Sense on USB (flycam firmware) ------------------------------------------
class FcamParser:
    """Bytes in, frames out. Pure, so tests can feed it; resynchronises on the magic word."""

    def __init__(self):
        self.buf = bytearray()
        self.skipped = 0

    def feed(self, data: bytes, t: float) -> list[Frame]:
        out = []
        self.buf.extend(data)
        while True:
            i = self.buf.find(MAGIC)
            if i < 0:
                keep = len(MAGIC) - 1  # the magic may be split across two reads
                self.skipped += max(0, len(self.buf) - keep)
                del self.buf[: max(0, len(self.buf) - keep)]
                return out
            if i:
                self.skipped += i
                del self.buf[:i]
            if len(self.buf) < HEADER.size:
                return out
            _, seq, ms, n = HEADER.unpack_from(self.buf)
            if len(self.buf) < HEADER.size + 2:
                return out
            if not 0 < n <= MAX_JPEG or self.buf[HEADER.size : HEADER.size + 2] != b"\xff\xd8":
                del self.buf[: len(MAGIC)]  # "FCAM" by chance inside other bytes
                continue
            if len(self.buf) < HEADER.size + n:
                return out
            out.append(Frame(bytes(self.buf[HEADER.size : HEADER.size + n]), t, seq, ms))
            del self.buf[: HEADER.size + n]


class GrayParser:
    """fly_cam_stream packets in, PNG frames out (lossless: the pixels are exactly the board's)."""

    def __init__(self):
        self.buf = bytearray()
        self.size = (0, 0)

    def feed(self, data: bytes, t: float) -> list[Frame]:
        import cv2
        import numpy as np

        out = []
        self.buf.extend(data)
        while True:
            i = self.buf.find(GRAY_MAGIC)
            if i < 0:
                del self.buf[: max(0, len(self.buf) - 3)]
                return out
            del self.buf[:i]
            if len(self.buf) < GRAY_HEADER.size:
                return out
            _, w, h, n, us = GRAY_HEADER.unpack_from(self.buf)
            if not (0 < w <= 320 and 0 < h <= 320):
                del self.buf[:1]  # the magic bytes by chance inside pixel data
                continue
            end = GRAY_HEADER.size + w * h
            if len(self.buf) < end:
                return out
            img = np.frombuffer(bytes(self.buf[GRAY_HEADER.size : end]), np.uint8).reshape(h, w)
            del self.buf[:end]
            self.size = (w, h)
            out.append(Frame(cv2.imencode(".png", img)[1].tobytes(), t, n, us // 1000, "png"))


def find_xiao_ports() -> list[str]:
    from serial.tools import list_ports

    return [p.device for p in list_ports.comports() if p.vid == XIAO_VID]


class XiaoUsb(Source):
    kind = "xiao"

    def __init__(self, port: str = "", size: str = "", quality: int | None = None):
        super().__init__()
        self.port, self.size, self.quality = port, size, quality
        self.ser = None

    def _ask_info(self, seconds: float = 6.0) -> dict:
        end, buf, nxt = time.monotonic() + seconds, bytearray(), 0.0
        while time.monotonic() < end:
            if time.monotonic() >= nxt:
                self.ser.write(b"X\n?\n")
                nxt = time.monotonic() + 1.0
            buf.extend(self.ser.read(4096))
            for raw in bytes(buf).split(b"\n"):
                raw = raw.strip()
                if raw.startswith(b'{"flycam"') and raw.endswith(b"}"):
                    try:
                        return json.loads(raw)
                    except ValueError:
                        pass
            del buf[:-2000]
        raise CameraError(
            f"{self.port} did not answer as flycam. Flash it once: firmware/xiao-esp32s3/flash.sh"
        )

    def start(self) -> None:
        import serial

        if not self.port:
            ports = find_xiao_ports()
            if not ports:
                raise CameraError("no XIAO ESP32-S3 on USB (no Espressif serial port found)")
            self.port = ports[0]
        try:
            self.ser = serial.Serial()
            self.ser.port, self.ser.baudrate, self.ser.timeout, self.ser.write_timeout = self.port, 115200, 0.05, 1.0
            self.ser.dtr = self.ser.rts = False  # do not restart the board by opening its port
            self.ser.open()
        except OSError as e:
            raise CameraError(f"cannot open {self.port}: {e} (is another program reading it?)") from e
        heard, end = bytearray(), time.monotonic() + 1.2  # fly_cam_stream talks without being asked
        while time.monotonic() < end and heard.count(GRAY_MAGIC) < 3:
            heard.extend(self.ser.read(4096))
        if heard.count(GRAY_MAGIC) >= 3:
            self.gray = True
            self.info = {"firmware": "fly_cam_stream", "port": self.port, "format": "gray, saved as PNG"}
            Source.start(self)
            return
        self.info = self._ask_info()
        if not self.info.get("camera"):
            raise CameraError(
                "the XIAO answers but found no camera: press the camera board firmly onto its "
                "connector (the Sense expansion board), then unplug and replug USB"
            )
        if self.size:
            self.ser.write(f"F{SIZES[self.size]}\n".encode())
        if self.quality:
            self.ser.write(f"Q{int(self.quality)}\n".encode())
        if self.size or self.quality:
            time.sleep(0.3)
            self.info = self._ask_info()
        self.ser.reset_input_buffer()
        self.ser.write(b"S\n")
        super().start()

    gray = False

    def _run(self) -> None:
        parser, last = GrayParser() if self.gray else FcamParser(), time.monotonic()
        while not self._stop.is_set():
            data = self.ser.read(max(1, self.ser.in_waiting or 0))
            now = time.monotonic()
            if data:
                for f in parser.feed(data, now):
                    last = now
                    self._put(f)
                if self.gray and parser.size[0]:
                    self.info["size"] = f"{parser.size[0]}x{parser.size[1]}"
            elif now - last > 1.5 and not self.gray:  # it stops when a write to us timed out: ask again
                self.ser.write(b"S\n")
                last = now

    def stop(self) -> None:
        super().stop()
        if self.ser is not None:
            for f in (lambda: self.gray or self.ser.write(b"X\n"), self.ser.close):
                try:
                    f()
                except Exception:  # noqa: BLE001, S110 - best-effort
                    pass


# ---- MJPEG over HTTP ------------------------------------------------------------------------
def stream_url(url: str) -> str:
    """http://192.168.4.1 -> http://192.168.4.1:81/stream (flycam and CameraWebServer both)."""
    from urllib.parse import urlsplit

    u = urlsplit(url if "://" in url else "http://" + url)
    if u.path not in ("", "/"):
        return u.geturl()
    return f"{u.scheme}://{u.hostname}:{u.port or 81}/stream"


class JpegScanner:
    """Cuts JPEGs out of a byte stream by their start and end markers (multipart or not)."""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        out = []
        self.buf.extend(data)
        while True:
            a = self.buf.find(b"\xff\xd8\xff")
            if a < 0:
                del self.buf[:-2]
                return out
            b = self.buf.find(b"\xff\xd9", a + 3)
            if b < 0:
                del self.buf[:a]
                if len(self.buf) > MAX_JPEG:
                    self.buf.clear()
                return out
            out.append(bytes(self.buf[a : b + 2]))
            del self.buf[: b + 2]


class HttpMjpeg(Source):
    kind = "http"

    def __init__(self, url: str):
        super().__init__()
        self.url = stream_url(url)
        self.resp = None

    def start(self) -> None:
        try:
            self.resp = urllib.request.urlopen(self.url, timeout=5)  # a camera URL the user gave
        except OSError as e:
            raise CameraError(
                f"no stream at {self.url}: {e}. For flycam, join the WiFi network flycam-XXXX first"
            ) from e
        self.info = {"url": self.url}
        super().start()

    def _run(self) -> None:
        scan, seq = JpegScanner(), 0
        while not self._stop.is_set():
            data = self.resp.read1(65536)
            if not data:
                raise CameraError("the stream ended")
            for jpeg in scan.feed(data):
                self._put(Frame(jpeg, time.monotonic(), seq))
                seq += 1

    def stop(self) -> None:
        self._stop.set()
        try:
            self.resp.close()
        except Exception:  # noqa: BLE001, S110
            pass
        super().stop()


# ---- the kit's Grove Vision AI V2 -----------------------------------------------------------
class Grove(Source):
    kind = "grove"

    def __init__(self, port: str = "", skip: tuple = ()):
        super().__init__()
        self.port, self.skip = port, skip

    def start(self) -> None:
        from dog_follow.camera import CMD_SAMPLE, Camera, FrameReader
        from fly_pursuit import usbcam

        self.port = self.port or usbcam.find_camera_port(skip=self.skip) or ""
        if not self.port:
            raise CameraError("Grove Vision AI V2 not found: plug its own USB-C cable into the laptop")
        self.cam = Camera(self.port, FrameReader(), CMD_SAMPLE)
        self.cam.start()
        self.info = {"port": self.port, "size": "240x240"}
        super().start()

    def _run(self) -> None:
        last, seq = 0.0, 0
        while not self._stop.wait(0.004):
            if self.cam.error:
                raise CameraError(self.cam.error)
            jpeg, t = self.cam.reader.latest()
            if jpeg is not None and t != last:
                last = t
                self._put(Frame(jpeg, t, seq))
                seq += 1

    def stop(self) -> None:
        super().stop()
        if hasattr(self, "cam"):
            self.cam.stop()


# ---- laptop camera, synthetic walk ----------------------------------------------------------
class Webcam(Source):
    kind = "webcam"

    def __init__(self, index: int = 0):
        super().__init__()
        self.index = index

    def start(self) -> None:
        import cv2

        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise CameraError(
                f"webcam {self.index} did not open: allow camera access for this terminal app in "
                "System Settings > Privacy & Security > Camera"
            )
        self.info = {"index": self.index}
        super().start()

    def _run(self) -> None:
        import cv2

        seq = 0
        while not self._stop.is_set():
            ok, img = self.cap.read()
            if not ok:
                raise CameraError("the webcam stopped")
            img = cv2.resize(img, (320, int(320 * img.shape[0] / img.shape[1])))
            ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                self._put(Frame(enc.tobytes(), time.monotonic(), seq))
                seq += 1

    def stop(self) -> None:
        super().stop()
        if hasattr(self, "cap"):
            self.cap.release()


class Mock(Source):
    kind = "mock"

    def start(self) -> None:
        import cv2
        import numpy as np

        from .scene import FPS, make_walk

        frames, _, _ = make_walk(30, shape=(120, 160), seed=7)
        self.fps = FPS
        self.jpegs = [cv2.imencode(".jpg", (np.clip(f, 0, 1) * 255).astype(np.uint8))[1].tobytes()
                      for f in frames]
        self.info = {"size": "160x120", "synthetic": True}
        super().start()

    def _run(self) -> None:
        seq = 0
        while not self._stop.wait(1 / self.fps):
            self._put(Frame(self.jpegs[seq % len(self.jpegs)], time.monotonic(), seq, int(seq * 1000 / self.fps)))
            seq += 1


def open_camera(spec: str, port: str = "", size: str = "", quality: int | None = None,
                webcam: int = 0, mock: bool = False, robot_port: str | None = None) -> Source:
    """``spec``: auto | xiao | grove | webcam | mock | a URL. ``auto``: the XIAO if one is on
    USB, else the Grove camera; the synthetic walk with ``mock``."""
    if spec.startswith(("http://", "https://")) or spec[:1].isdigit():
        return HttpMjpeg(spec)
    if spec == "auto":
        spec = "mock" if mock else "xiao" if (port and "usbmodem" in port) or find_xiao_ports() else "grove"
    if spec == "xiao":
        return XiaoUsb(port, size, quality)
    if spec == "grove":
        return Grove(port, skip=(robot_port,))
    if spec == "webcam":
        return Webcam(webcam)
    if spec == "mock":
        return Mock()
    raise CameraError(f"unknown camera {spec!r}")
