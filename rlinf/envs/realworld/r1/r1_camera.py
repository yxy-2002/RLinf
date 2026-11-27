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

"""Camera backed by the image channel of ``r1_rlinf_bridge``.

The bridge forwards the robot's compressed JPEG topics without decoding them
as multipart messages ``[camera name, JSON header, jpeg bytes]``. This camera
subscribes to one name and decodes at a reduced size: observations are
128x128, so the 1280x1056 wrist image is decoded at 1/4 scale directly
(``cv2.IMREAD_REDUCED_COLOR_4``), which skips most of the decoding work.
"""

from __future__ import annotations

import json
import time
from typing import Optional

import cv2
import numpy as np

from rlinf.envs.realworld.common.camera.base_camera import BaseCamera, CameraInfo
from rlinf.utils.logging import get_logger

_REDUCED_FLAGS = {
    1: cv2.IMREAD_COLOR,
    2: cv2.IMREAD_REDUCED_COLOR_2,
    4: cv2.IMREAD_REDUCED_COLOR_4,
    8: cv2.IMREAD_REDUCED_COLOR_8,
}


def choose_reduction(height: int, width: int, min_side: int) -> int:
    """Largest JPEG decode reduction that keeps the short side >= ``min_side``."""
    for factor in (8, 4, 2):
        if min(height, width) // factor >= min_side:
            return factor
    return 1


class R1BridgeCamera(BaseCamera):
    """One camera stream from the bridge's image channel (``camera_type: r1_bridge``).

    ``camera_info.serial_number`` is the bridge camera name (``hand_left`` or
    ``head``). Frames are BGR ``uint8``, like the other camera backends.

    Args:
        camera_info: Camera descriptor; ``fps`` caps the decode rate.
        endpoint: Bridge image channel, e.g. ``tcp://127.0.0.1:5592``.
        min_side: Keep at least this many pixels on the short side after the
            reduced decode (2x the 128-pixel observation by default).
    """

    def __init__(self, camera_info: CameraInfo, endpoint: str, min_side: int = 256):
        import zmq

        super().__init__(camera_info)
        self._logger = get_logger()
        self._zmq = zmq
        self._endpoint = endpoint
        self._name = camera_info.serial_number
        self._min_side = int(min_side)
        self._flag: Optional[int] = None
        self._last_seq: Optional[int] = None
        self.last_header: Optional[dict] = None
        self._ctx = zmq.Context()
        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.setsockopt(zmq.LINGER, 0)
        self._sub.setsockopt(zmq.RCVHWM, 4)
        # PUB-side prefix filter; the exact name is checked again on receive.
        self._sub.setsockopt(zmq.SUBSCRIBE, self._name.encode())
        self._sub.connect(endpoint)

    def _latest_message(self) -> Optional[tuple[dict, bytes]]:
        """Drain the socket and return the newest message for this camera."""
        zmq = self._zmq
        latest = None
        while True:
            try:
                name, header, data = self._sub.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                return latest
            if name.decode(errors="replace") == self._name:
                latest = (json.loads(header), data)

    def _read_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        waited_since = time.monotonic()
        warned = False
        while not self._stop_capture.is_set():
            message = self._latest_message()
            if message is None:
                self._sub.poll(100)
                if not warned and time.monotonic() - waited_since > 2.0:
                    self._logger.warning(
                        "[%s] no frames from the R1 bridge on %s for 2 s",
                        self.name,
                        self._endpoint,
                    )
                    warned = True
                continue
            header, data = message
            frame = self._decode(data)
            if frame is None:
                self._logger.warning("[%s] could not decode a JPEG frame", self.name)
                continue
            self._last_seq = header.get("seq")
            self.last_header = header
            return True, frame
        return False, None

    def _decode(self, data: bytes) -> Optional[np.ndarray]:
        buffer = np.frombuffer(data, dtype=np.uint8)
        if self._flag is None:
            frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if frame is None:
                return None
            factor = choose_reduction(frame.shape[0], frame.shape[1], self._min_side)
            self._flag = _REDUCED_FLAGS[factor]
            self._logger.info(
                "[%s] %dx%d JPEG from the R1 bridge, decoding at 1/%d",
                self.name,
                frame.shape[1],
                frame.shape[0],
                factor,
            )
            if factor == 1:
                return frame
        return cv2.imdecode(buffer, self._flag)

    def _close_device(self) -> None:
        self._sub.close(0)
        self._ctx.term()
