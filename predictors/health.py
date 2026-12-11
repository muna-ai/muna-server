#
#   Muna
#   Copyright © 2026 NatML Inc. All Rights Reserved.
#

"""
Health probe.

We use this to ensure that each active server instance 
can successfully make predictions.
"""


# /// script
# requires-python = ">=3.11"
# dependencies = ["muna"]
# ///

from muna import compile

@compile(
    tag="@muna/health",
    access="unlisted",
    targets=[
        "arm64-apple-darwin",
        "x86_64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc"
    ]
)
def health() -> None:
    """
    Health probe.
    """