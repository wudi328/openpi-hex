"""HEX native Joint serving. Requires the ACT/DP deployment paths set by run_pi05."""

import cv2
from dp.gripper_filter import GripperProcessor
import numpy as np
from simulation.shared.action_contract import ABS_ACTION_SPACE
from simulation.shared.action_contract import RobotContract
from simulation_proto.loop import InferenceLoop
from simulation_proto.loop import smooth
from simulation_proto.protocol.action import encode_action
from simulation_proto.protocol.observation import decode_observation

# HexOutputs returns [L6, LG, R6, RG]; native Joint expects [L6, R6, LG, RG].
_TO_NATIVE = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13]


class HexPolicy:
    def __init__(self, model, *, steps, prompt, gripper):
        self.contract = RobotContract(action_space=ABS_ACTION_SPACE)
        if list(self.contract.active_arms) != ["left", "right"] or self.contract.action_dim != len(_TO_NATIVE):
            raise ValueError("Expected HEX left/right Joint contract")
        if type(steps) is not int or not 1 <= steps <= 16:
            raise ValueError("steps must be in [1, 16]")
        self.steps = steps
        self.model = model
        self.prompt = prompt
        self.mode = gripper["mode"]
        count = {"shared": 1, "independent": 2, "continuous": 0}[self.mode]
        options = {k: v for k, v in gripper.items() if k != "mode"}
        self.filters = [GripperProcessor(control_freq=self.contract.control_hz, **options) for _ in range(count)]

    def reset(self):
        for processor in self.filters:
            processor.reset()

    def predict(self, obs):
        images = {key: camera["rgb"].transpose(2, 0, 1) for key, camera in obs["sensor_data"].items()}
        inputs = {"state": obs["agent"]["qpos"], "images": images, "prompt": self.prompt}
        actions = np.asarray(self.model.infer(inputs)["actions"], dtype=np.float32)
        if actions.shape != (16, len(_TO_NATIVE)) or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite HEX actions (16, 14), got {actions.shape}")
        # AbsoluteActions already restored joint positions. Never add qpos here.
        return actions[: self.steps, _TO_NATIVE]

    def filter_grips(self, joint):
        if self.mode == "shared":
            return self.filters[0].process_block(joint, self.contract.n_arm)
        grips = joint[:, self.contract.n_arm :]
        np.clip(grips, 0, 1, out=grips)
        for channel, processor in enumerate(self.filters):
            grips[:, channel] = [processor.step(value) for value in grips[:, channel]]
        return joint


class ZenohPolicyServer(InferenceLoop):
    """Keep native latest-frame polling, enable/reset and final pre-publish check."""

    def infer(self, payload):
        c = self.policy.contract
        try:
            obs, header = decode_observation(payload, c)
        except (KeyError, ValueError, TypeError, IndexError, OverflowError, cv2.error) as error:
            self._error(error)
            return None
        qpos = obs["agent"]["qpos"]
        joint = smooth(self.policy.predict(obs), c.n_arm, self.k)
        if self.clip:
            delta = joint[0, : c.n_arm] - qpos[: c.n_arm]
            excess = delta - np.clip(delta, -self.clip, self.clip)
            if np.max(np.abs(excess)) > 1e-6:
                if self.reject:
                    return None
                joint[:, : c.n_arm] -= excess
        joint, _ = self.guard.apply(joint, qpos, c.n_arm, self.ramp, self.first_max)
        return encode_action(self.policy.filter_grips(joint), header, c, mode="joint")
