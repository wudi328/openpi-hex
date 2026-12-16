"""Offline contract check with the real native codec, no checkpoint or Zenoh session."""

# Native codec imports require the configured ACT/DP paths below.
# ruff: noqa: E402
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from run_pi05 import add_deployment_paths
import yaml

cfg = yaml.safe_load(Path(__file__).with_name("pi05_joint.yaml").read_text(encoding="utf-8"))
add_deployment_paths(cfg["baselines"])

from hex_util_zenoh.proto_util import pack
from hex_util_zenoh.proto_util import unpack
from simulation_proto.benchmark import sample

from openpi.serving.zenoh_policy_server import HexPolicy
from openpi.serving.zenoh_policy_server import ZenohPolicyServer


def main():
    model = Mock()
    block = np.tile(np.arange(14, dtype=np.float32) / 20, (16, 1))
    block[:, [6, 13]] = [1, 0]
    model.infer.return_value = {"actions": block}
    options = dict(cfg["policy"], gripper={"mode": "independent"})
    policy = HexPolicy(model, **options)
    loop = ZenohPolicyServer(policy, **cfg["processing"])
    node = Mock()
    node.take_observation.return_value = sample(policy.contract)
    enable, disable = [pack({"inference_enabled": value}) for value in (True, False)]
    node.take_inference.side_effect = [None, enable, disable, enable, None]
    assert not loop.step(node)
    model.infer.assert_not_called()
    assert not loop.step(node)
    node.publish_action.assert_not_called()
    assert loop.step(node)
    inputs = model.infer.call_args.args[0]
    np.testing.assert_allclose(inputs["state"], [*(np.arange(1, 13) / 100), 0.2, 0.3])
    for name, red in zip(policy.contract.camera_names, (50, 80, 110), strict=True):
        image = inputs["images"][name]
        assert image.shape == (3, 256, 256)
        np.testing.assert_allclose(image[:, 0, 0], [red, 30, 20], atol=2)
    frame = unpack(node.publish_action.call_args.args[0])
    assert frame["header"] == {"secs": 1, "nsecs": 2}
    assert (frame["action_mode"], frame["arm_ctrl_mode"], frame["chunk_step_interval_ms"]) == ("abs", "pos", 33)
    np.testing.assert_allclose(frame["arm"]["left"], block[:15, :6])
    np.testing.assert_allclose(frame["arm"]["right"], block[:15, 7:13])
    assert frame["grip"] == {"left": [[1.0]] * 15, "right": [[0.0]] * 15}
    shared = HexPolicy(model, **cfg["policy"])
    encoded = ZenohPolicyServer(shared, **cfg["processing"]).infer(sample(shared.contract))
    assert unpack(encoded)["grip"] == {"left": [[0.0]] * 15, "right": [[0.0]] * 15}
    assert loop.infer(b"bad") is None
    print("HEX protocol check passed")


if __name__ == "__main__":
    main()
