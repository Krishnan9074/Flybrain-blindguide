"""How fly-flow appears in Flydeck: a card, a settings form, and how to start it."""

from flybrain_demo_api import DemoSpec, Option

SPEC = DemoSpec(
    id="fly-flow",
    title="Fly flow: visual emergency brake",
    summary="The fly's looming pathway (T4/T5 -> LPLC2, from FlyWire) watches the mouth camera "
    "and stops the walking dog when something comes at it.",
    module="fly_flow.cli",
    needs=("Bittle X (any link)", "Grove Vision AI V2 camera on its own USB cable"),
    moves_robot=True,
    supports_mock=True,
    options=(
        Option("brain", "choice", "fly-connectome", label="Brain",
               choices=("fly-connectome", "fly-rewired", "fly-random", "frame-diff/2", "frame-diff/4",
                        "farneback-divergence/2", "farneback-divergence/4"),
               help="the fly circuit, its shuffled controls, or a standard baseline"),
        Option("walk", "bool", False, label="Walk forward between stops",
               help="the legs walk; Flydeck asks you to confirm space"),
    ),
    guide="README.md",
    legs_move=lambda options: bool(options.get("walk")),
    http_port=8815,
)
