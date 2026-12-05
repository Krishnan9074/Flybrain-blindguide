"""How fly-collect appears in Flydeck (which gives it the app's Bluetooth permission)."""

from flybrain_demo_api import DemoSpec, Option

SPEC = DemoSpec(
    id="fly-collect",
    title="Fly collect: record what the dog sees",
    summary="Drive the dog from the keyboard while every camera frame is saved with the gait "
    "that was running: training data for a navigation model.",
    module="fly_flow.collect",
    needs=("A camera: XIAO ESP32-S3 Sense with flycam (USB or its WiFi), or the Grove Vision AI V2 on USB",),
    moves_robot=True,
    supports_mock=True,
    options=(
        Option("name", "str", "session", label="Name", help="what this recording is of, e.g. hallway"),
        Option("camera", "str", "auto", label="Camera",
               help="auto, xiao, grove, webcam, or a stream address such as http://192.168.4.1"),
        Option("rotate", "choice", "0", label="Turn picture clockwise", choices=("0", "90", "180", "270"),
               help="so that up is up; noted in the session, the saved pictures stay as they came"),
        Option("imu", "bool", False, label="Record yaw, pitch and roll"),
    ),
    guide="README.md",
    http_port=8816,
)
