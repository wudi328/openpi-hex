"""Offline contract check with the real native codec, no checkpoint or Zenoh session."""

# ruff: noqa: PLC0415
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import yaml


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from openpi.serving.hex.protocol import pack
    from openpi.serving.hex.protocol import sample
    from openpi.serving.hex.protocol import unpack
    from openpi.serving.zenoh_policy_server import HexPolicy
    from openpi.serving.zenoh_policy_server import ZenohPolicyServer

    cfg = yaml.safe_load(Path(__file__).with_name("pi05_joint.yaml").read_text(encoding="utf-8"))
    model = Mock()
    block = np.tile(np.arange(14, dtype=np.float32) / 20, (16, 1))
    block[:, [6, 13]] = [1, 0]
    model.infer.return_value = {"actions": block}
    options = dict(cfg["policy"], gripper={"mode": "independent"})
    policy = HexPolicy(model, **options)
    loop = ZenohPolicyServer(policy, **cfg["processing"])
    node = Mock()
    payload = sample(policy.contract)
    observation = unpack(payload)
    assert set(observation["camera"]) == {"overhead", "left_wrist", "right_wrist"}
    node.take_observation.return_value = payload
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
    # A rejected block must not consume the first-block protection. Re-enable re-arms it.
    guarded = ZenohPolicyServer(policy, joint_clip=0.1, joint_clip_mode="reject", first_step_max=0.02)
    node.take_inference.side_effect = [enable, None, None, None, None, None, disable, enable, None]
    assert not guarded.step(node)
    block[:, :6] = np.arange(1, 7) / 100 + 0.05
    block[:, 7:13] = np.arange(7, 13) / 100 + 0.05
    for expected in (0.03, 0.06, None, 0.03):
        published = guarded.step(node)
        assert published == (expected is not None)
        if published:
            output = unpack(node.publish_action.call_args.args[0])
            np.testing.assert_allclose(output["arm"]["left"][0][0], expected, atol=1e-6)
    assert loop.infer(b"bad") is None
    print("HEX protocol check passed")


if __name__ == "__main__":
    main()
