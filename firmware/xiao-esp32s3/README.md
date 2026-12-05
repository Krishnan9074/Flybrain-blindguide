# XIAO ESP32-S3 Sense firmware

The XIAO is the dog's eye: the Petoi camera cannot give raw pictures, this board can.

## flycam (in this folder)

Sends colour JPEGs (160x120 to 640x480, default 320x240) two ways at once: framed on the USB
serial port, and as an MJPEG stream on its own WiFi access point `flycam-XXXX` (password
`flybrain`, http://192.168.4.1). The protocol is at the top of [flycam/flycam.ino](flycam/flycam.ino).

```bash
brew install arduino-cli
arduino-cli core install esp32:esp32 --additional-urls \
  https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
firmware/xiao-esp32s3/flash.sh            # builds, then flashes the first /dev/cu.usbmodem* port
uv run fly-collect --probe                # frame size and rate
```

**Status: it compiles (arduino-esp32 4.0.0, 1.03 MB); it has not run on a board yet.** Flashing
replaces whatever the board runs now, so save that first:
`esptool --port /dev/cu.usbmodemXXXX read-flash 0 0x800000 backup.bin`.

## fly_cam_stream (not in this repository)

The board on our table currently runs `fly_cam_stream`: 48x48 gray frames, raw, on USB only.
`fly-collect` reads that too, with no flashing (it listens and tells the two firmwares apart).
Checked on the board 2026-12-05: 16 frames a second arrived, none lost.

Only one program can read the board's USB port at a time, and only one firmware can be on it.
