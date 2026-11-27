# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
from typing import Optional

from ..hardware import (
    Hardware,
    HardwareConfig,
    HardwareInfo,
    HardwareResource,
    NodeHardwareConfig,
)


@dataclass
class R1HWInfo(HardwareInfo):
    """Hardware information for the R1 robot (left arm + left Ruiyan hand)."""

    config: "R1Config"


@Hardware.register()
class R1Robot(Hardware):
    """R1 humanoid reached through the ``r1_rlinf_bridge`` ROS 2 node.

    The bridge runs next to the robot's ROS 2 graph on the robot NUC and talks
    to RLinf over local ZMQ, so the node that owns this hardware is the node
    that runs the bridge.
    """

    HW_TYPE = "R1"

    @classmethod
    def enumerate(
        cls, node_rank: int, configs: Optional[list["R1Config"]] = None
    ) -> Optional[HardwareResource]:
        """Return the R1 configs of ``node_rank`` (explicit configs only)."""
        assert configs is not None, "R1 hardware requires explicit configurations."
        infos = [
            R1HWInfo(type=cls.HW_TYPE, model=cls.HW_TYPE, config=config)
            for config in configs
            if isinstance(config, R1Config) and config.node_rank == node_rank
        ]
        if infos:
            return HardwareResource(type=cls.HW_TYPE, infos=infos)
        return None


@NodeHardwareConfig.register_hardware_config(R1Robot.HW_TYPE)
@dataclass
class R1Config(HardwareConfig):
    """Configuration for an R1 robot behind ``r1_rlinf_bridge``."""

    bridge_host: str = "127.0.0.1"
    """Bridge address; it listens on 127.0.0.1 only."""

    cmd_port: int = 5590
    """REQ/REP command port."""

    state_port: int = 5591
    """PUB/SUB state port (100 Hz JSON)."""

    image_port: int = 5592
    """PUB/SUB image port (JPEG passthrough)."""

    camera_serials: Optional[list[str]] = None
    """Bridge camera names, e.g. ``["hand_left", "head"]``."""

    controller_node_rank: Optional[int] = None
    """Node rank for :class:`R1Controller`; ``None`` co-locates it with the env
    worker. It must be the node running the bridge."""

    require_dry_run: bool = False
    """Refuse to start unless the bridge runs with ``dry_run:=true``."""

    def __post_init__(self):
        """Validate ports and normalize camera names."""
        super().__post_init__()
        for name in ("cmd_port", "state_port", "image_port"):
            port = getattr(self, name)
            assert isinstance(port, int) and 0 < port < 65536, (
                f"'{name}' in R1 config must be a TCP port, got {port!r}."
            )
        if self.camera_serials is not None:
            self.camera_serials = [str(name) for name in self.camera_serials]
