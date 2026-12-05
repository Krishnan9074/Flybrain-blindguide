"""Spoken alerts, played in the ear the danger is on (AirPods or any stereo output).

macOS ``say`` renders each phrase once to a WAV; we pan it (left / right / both) and play it
with ``afplay`` on the Mac's current output, which is the AirPods when they are connected.
Phrases are rendered ahead of time in a background thread so an alert starts at once.
A newer alert cuts off one still playing.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

RATE = 230  # words per minute: an alert must finish before the thing arrives
NEAR, FAR = 1.0, 0.2  # ear gains: the danger's side, the other side


def ear_gains(side: float) -> tuple[float, float]:
    """(left, right) gain for a danger at ``side`` (-1 left .. +1 right)."""
    if side < -0.25:
        return NEAR, FAR
    if side > 0.25:
        return FAR, NEAR
    return NEAR, NEAR


class Voice:
    def __init__(self):
        self.ok = bool(shutil.which("say") and shutil.which("afplay"))
        self.dir = Path(tempfile.mkdtemp(prefix="fly-flow-voice-"))
        self.cache: dict[tuple[str, tuple[float, float]], Path] = {}
        self.lock = threading.Lock()
        self.player: subprocess.Popen | None = None

    def _render(self, text: str, gains: tuple[float, float]) -> Path:
        key = (text, gains)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        n = len(self.cache)
        mono = self.dir / f"m{n}.wav"
        subprocess.run(["say", "-r", str(RATE), "-o", str(mono), "--file-format=WAVE",
                        "--data-format=LEI16@22050", text], check=True, capture_output=True)
        with wave.open(str(mono)) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
        stereo = np.stack([pcm * gains[0], pcm * gains[1]], 1).clip(-32768, 32767).astype(np.int16)
        out = self.dir / f"s{n}.wav"
        with wave.open(str(out), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(22050)
            w.writeframes(stereo.tobytes())
        with self.lock:
            self.cache[key] = out
        return out

    def prerender(self, phrases: list[tuple[str, float]]) -> None:
        """Render (text, side) pairs in the background."""
        if not self.ok:
            return

        def run():
            for text, side in phrases:
                try:
                    self._render(text, ear_gains(side))
                except Exception:  # noqa: BLE001, S112 - a missing phrase renders on demand
                    continue

        threading.Thread(target=run, daemon=True).start()

    def say(self, text: str, side: float) -> None:
        """Play ``text`` panned to ``side`` without blocking the caller."""
        if not self.ok:
            return

        def run():
            try:
                path = self._render(text, ear_gains(side))
            except Exception:  # noqa: BLE001 - fall back to plain speech
                subprocess.Popen(["say", "-r", str(RATE), text])
                return
            if self.player and self.player.poll() is None:
                self.player.terminate()  # the newest danger wins
            self.player = subprocess.Popen(["afplay", str(path)], stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL)

        threading.Thread(target=run, daemon=True).start()


if __name__ == "__main__":  # ear check: left, both, right
    import time

    v = Voice()
    for text, side in (("Left ear", -1.0), ("Both ears", 0.0), ("Right ear", 1.0)):
        v.say(text, side)
        time.sleep(1.5)
