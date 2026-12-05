"""fly-collect: the camera byte parsers, and a whole recording on the simulator."""

import json
import threading
import time
import urllib.request

from fly_flow.cameras import (
    GRAY_HEADER,
    GRAY_MAGIC,
    HEADER,
    FcamParser,
    GrayParser,
    JpegScanner,
    stream_url,
)
from fly_flow.collect import jpeg_size, main
from fly_flow.collect_flydeck import SPEC
from fly_flow.dataset import load_session, to_npz

JPEG = b"\xff\xd8\xff\xe0" + b"picture" * 20 + b"\xff\xd9"


def packet(seq: int, jpeg: bytes = JPEG) -> bytes:
    return HEADER.pack(b"FCAM", seq, seq * 40, len(jpeg)) + jpeg


def test_fcam_frames_survive_any_split():
    data = b'{"flycam":"0.1.0"}\r\n' + packet(0) + packet(1) + b"FCAM junk" + packet(2)
    for step in (1, 7, 64, len(data)):
        p, got = FcamParser(), []
        for i in range(0, len(data), step):
            got += p.feed(data[i : i + step], 1.0)
        assert [f.seq for f in got] == [0, 1, 2], step
        assert all(f.jpeg == JPEG and f.cam_ms == f.seq * 40 for f in got)


def test_fly_cam_stream_gray_frames_become_exact_pngs():
    import io

    import numpy as np
    from PIL import Image

    imgs = [np.random.default_rng(k).integers(0, 256, (48, 48), dtype=np.uint8) for k in range(3)]
    imgs[1][0, :4] = list(GRAY_MAGIC)  # the magic inside the pixels must not split a frame
    data = b"INFO pid=0x3660\n" + b"".join(
        GRAY_HEADER.pack(GRAY_MAGIC, 48, 48, k, k * 21000) + im.tobytes() for k, im in enumerate(imgs))
    p, got = GrayParser(), []
    for i in range(0, len(data), 333):
        got += p.feed(data[i : i + 333], 1.0)
    assert [(f.seq, f.cam_ms, f.ext) for f in got] == [(0, 0, "png"), (1, 21, "png"), (2, 42, "png")]
    assert all((np.asarray(Image.open(io.BytesIO(f.jpeg))) == im).all() for f, im in zip(got, imgs, strict=True))
    assert jpeg_size(got[0].jpeg) == (48, 48)


def test_jpegs_are_cut_out_of_a_multipart_stream():
    part = b"\r\n--b\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(JPEG) + JPEG
    s, got = JpegScanner(), []
    for i in range(0, len(part * 3), 50):
        got += s.feed((part * 3)[i : i + 50])
    assert got == [JPEG] * 3


def test_stream_url():
    assert stream_url("http://192.168.4.1") == "http://192.168.4.1:81/stream"
    assert stream_url("192.168.4.1") == "http://192.168.4.1:81/stream"
    assert stream_url("http://10.0.0.5:8080/video") == "http://10.0.0.5:8080/video"


def test_spec_is_valid():
    SPEC.validate()
    assert SPEC.argv("mock", {}, 0)[0] == "--mock"
    assert "--i-have-space" in SPEC.argv("ble", {}, 0, "Bittle05", space_confirmed=True)


def post(port: int, cmd: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/command", json.dumps(cmd).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=2).read())


def test_records_frames_gaits_and_marks_on_the_simulator(tmp_path):
    port = 8899
    done = []
    run = threading.Thread(target=lambda: done.append(main(
        ["--mock", "--http-port", str(port), "--duration", "4", "--out", str(tmp_path), "--name", "sim run"])))
    run.start()
    for _ in range(100):  # until the dashboard answers
        try:
            assert post(port, {"cmd": "ping"})["ok"]
            break
        except OSError:
            time.sleep(0.1)
    time.sleep(0.8)
    assert post(port, {"cmd": "gait", "value": "forward"}) == {"ok": True, "gait": "wkF"}
    assert post(port, {"cmd": "mark", "value": "door"})["ok"]
    assert not post(port, {"cmd": "gait", "value": "fly"})["ok"]
    run.join(20)
    assert done == [0]

    (folder,) = tmp_path.iterdir()
    assert folder.name.startswith("sim-run-")
    s = load_session(folder)
    assert len(s) > 15 and s.meta["frames"] == len(s) and s.meta["camera"] == "mock"
    assert s.rows[0]["gait"] == "up" and s.rows[-1]["gait"] == "wkF" and s.rows[-1]["mark"] == "door"
    assert all(b["t"] > a["t"] >= 0 for a, b in zip(s.rows, s.rows[1:], strict=False))
    assert [e["kind"] for e in s.events] == ["recording", "gait", "mark"]
    assert s.image(0).shape == (120, 160, 3)
    assert jpeg_size((folder / s.rows[0]["file"]).read_bytes()) == (160, 120)
    path, n = to_npz(folder)
    assert n == len(s) and path.exists()


def test_rotation_is_applied_on_loading(tmp_path):
    assert main(["--mock", "--http-port", "0", "--duration", "1.5", "--out", str(tmp_path), "--rotate", "90"]) == 0
    (folder,) = tmp_path.iterdir()
    assert load_session(folder).image(0).shape == (160, 120, 3)
