#!/bin/sh
# Build a sketch of this folder and flash it to a XIAO ESP32-S3 Sense on USB.
#
#   firmware/xiao-esp32s3/flash.sh flybrain                       # the fly circuit on the board
#   firmware/xiao-esp32s3/flash.sh flycam                         # JPEG camera
#   firmware/xiao-esp32s3/flash.sh flybrain /dev/cu.usbmodem2101  # a given port
#   firmware/xiao-esp32s3/flash.sh flybrain --build-only
#
# Needs arduino-cli (brew install arduino-cli) and, once:
#   arduino-cli core install esp32:esp32 --additional-urls \
#     https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
#
# If the upload cannot connect: hold the board's B (boot) button, plug the USB cable in, release.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
fqbn="esp32:esp32:XIAO_ESP32S3:PSRAM=opi,USBMode=hwcdc,CDCOnBoot=default"
sketch="${1:?which sketch: flybrain or flycam}"
shift
out="${TMPDIR:-/tmp}/$sketch-build"

arduino-cli compile --fqbn "$fqbn" --build-path "$out" "$here/$sketch"
[ "${1:-}" = "--build-only" ] && exit 0

port="${1:-$(ls /dev/cu.usbmodem* 2>/dev/null | head -1)}"
[ -n "$port" ] || { echo "no /dev/cu.usbmodem* port: plug the board in, or give its port" >&2; exit 1; }
arduino-cli upload --fqbn "$fqbn" --build-path "$out" -p "$port" "$here/$sketch"
echo "flashed $sketch to $port"
