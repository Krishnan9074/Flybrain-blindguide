#!/bin/sh
# Build flycam and flash it to a XIAO ESP32-S3 Sense on USB.
#
#   firmware/xiao-esp32s3/flash.sh                      # the first /dev/cu.usbmodem* port
#   firmware/xiao-esp32s3/flash.sh /dev/cu.usbmodem2101
#   firmware/xiao-esp32s3/flash.sh --build-only
#
# Needs arduino-cli (brew install arduino-cli) and, once:
#   arduino-cli core install esp32:esp32 --additional-urls \
#     https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
#
# If the upload cannot connect: hold the board's B (boot) button, plug the USB cable in, release.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
fqbn="esp32:esp32:XIAO_ESP32S3:PSRAM=opi,USBMode=hwcdc,CDCOnBoot=default"
out="${TMPDIR:-/tmp}/flycam-build"

arduino-cli compile --fqbn "$fqbn" --build-path "$out" "$here/flycam"
[ "${1:-}" = "--build-only" ] && exit 0

port="${1:-$(ls /dev/cu.usbmodem* 2>/dev/null | head -1)}"
[ -n "$port" ] || { echo "no /dev/cu.usbmodem* port: plug the board in, or give its port" >&2; exit 1; }
arduino-cli upload --fqbn "$fqbn" --build-path "$out" -p "$port" "$here/flycam"
echo "flashed $port. Check it: uv run fly-collect --probe"
