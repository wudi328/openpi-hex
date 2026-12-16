"""MessagePack wire format used by HEX proto_util, restricted to absolute joint control."""

from types import MappingProxyType

import cv2
import msgpack
import numpy as np


class RobotContract:
    """Fixed π₀.₅ HEX layout: left six, right six, left grip, right grip."""

    active_arms = ("left", "right")
    n_arm = 12
    action_dim = 14
    control_hz = 30.0
    camera_keys = MappingProxyType(
        {"base_camera": "overhead", "left_hand_camera": "left_wrist", "right_hand_camera": "right_wrist"}
    )
    camera_names = tuple(camera_keys)


def pack(frame):
    return msgpack.packb(frame, use_bin_type=True)


def unpack(payload):
    try:
        frame = msgpack.unpackb(payload, raw=False)
    except (ValueError, TypeError, OverflowError, msgpack.UnpackException) as error:
        raise ValueError(f"msgpack decode failed: {error}") from error
    if not isinstance(frame, dict):
        raise ValueError("Expected a MessagePack mapping")
    return frame


def decode_switch(payload):
    enabled = unpack(payload).get("inference_enabled")
    if type(enabled) is not bool:
        raise ValueError("Expected boolean inference_enabled")
    return enabled


def _check_stamp(header):
    if not isinstance(header, dict) or set(header) != {"secs", "nsecs"}:
        raise ValueError("Expected secs/nsecs header")
    if any(type(v) is not int for v in header.values()) or not 0 <= header["nsecs"] < 10**9:
        raise ValueError("Invalid timestamp")


def _vector(arm, key, width):
    value = np.asarray(arm[key])
    if value.shape != (width,) or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
        raise ValueError(f"Expected {width} finite numbers for {key}")
    return value


def _rgb(image):
    data = image["data"]
    if not isinstance(data, (bytes, bytearray, memoryview, list, tuple)) or not data:
        raise ValueError("Expected nonempty RGB image data")
    bgr = cv2.imdecode(np.frombuffer(bytes(data), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("RGB decode failed")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_observation(payload, contract):
    """Validate the full native frame but only materialize π₀.₅'s qpos and RGB inputs."""
    frame = unpack(payload)
    if set(frame) != {"header", "camera", "arm"}:
        raise ValueError("Expected native header/camera/arm frame")
    _check_stamp(frame["header"])
    positions, grips = [], []
    for name in contract.active_arms:
        arm = frame["arm"][name]
        positions.append(_vector(arm, "pos", 6))
        grips.append(_vector(arm, "grip_pos", 1))
        for key in ("vel", "eff"):
            _vector(arm, key, 6)
            _vector(arm, f"grip_{key}", 1)
        if np.linalg.norm(_vector(arm, "pose", 7)[3:]) < 1e-8:
            raise ValueError("Zero quaternion")
    cameras = {name: {"rgb": _rgb(frame["camera"][key]["rgb"])} for name, key in contract.camera_keys.items()}
    qpos = np.concatenate(positions + grips).astype(np.float32)
    return {"agent": {"qpos": qpos}, "sensor_data": cameras}, frame["header"]


def encode_action(joint, header, contract):
    _check_stamp(header)
    values = np.asarray(joint, dtype=np.float32)
    if values.ndim != 2 or not len(values) or values.shape[1] != contract.action_dim or not np.isfinite(values).all():
        raise ValueError(f"Expected a finite nonempty (T, {contract.action_dim}) joint block")
    return pack(
        {
            "header": header,
            "chunk_step_interval_ms": round(1000 / contract.control_hz),
            "action_mode": "abs",
            "arm_ctrl_mode": "pos",
            "arm": {"left": values[:, :6].tolist(), "right": values[:, 6:12].tolist()},
            "grip": {"left": values[:, 12:13].tolist(), "right": values[:, 13:14].tolist()},
        }
    )


def sample(contract):
    """Build the same synthetic observation for offline and loopback checks."""
    cameras = {}
    for i, key in enumerate(contract.camera_keys.values()):
        image = np.full((256, 256, 3), (20, 30, 50 + 30 * i), np.uint8)
        ok, jpeg = cv2.imencode(".jpg", image)
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        cameras[key] = {
            "rgb": {"data": jpeg.tobytes(), "width": 256, "height": 256, "encoding": "jpeg"},
            "depth": None,
        }
    arms = {}
    for i, name in enumerate(contract.active_arms):
        arms[name] = {
            "pos": [0.01 * (j + 1 + i * 6) for j in range(6)],
            "vel": [0.0] * 6,
            "eff": [0.0] * 6,
            "grip_pos": [0.2 + i * 0.1],
            "grip_vel": [0.0],
            "grip_eff": [0.0],
            "pose": [0.3, 0, 0.2, 1, 0, 0, 0],
        }
    return pack({"header": {"secs": 1, "nsecs": 2}, "camera": cameras, "arm": arms})
