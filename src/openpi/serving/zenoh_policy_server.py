"""HEX native Joint serving for π₀.₅."""

import logging
import time

import cv2
import numpy as np

from openpi.serving.hex.processing import GripperProcessor
from openpi.serving.hex.processing import ease_first_block
from openpi.serving.hex.processing import smooth
from openpi.serving.hex.protocol import RobotContract
from openpi.serving.hex.protocol import decode_observation
from openpi.serving.hex.protocol import decode_switch
from openpi.serving.hex.protocol import encode_action

# HexOutputs returns [L6, LG, R6, RG]; native Joint expects [L6, R6, LG, RG].
_TO_NATIVE = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13]


class HexPolicy:
    def __init__(self, model, *, steps, prompt, gripper):
        self.contract = RobotContract()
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


class ZenohPolicyServer:
    """Keep native latest-frame polling, enable/reset and final pre-publish check."""

    def __init__(
        self,
        policy,
        *,
        joint_clip=0.1,
        joint_clip_mode="clip",
        joint_smooth_k=1,
        ramp_in_steps=0,
        first_step_max=0.0,
        obs_timeout=float("inf"),
        poll_interval_s=0.002,
        max_error_logs=3,
    ):
        if not obs_timeout > 0 or not 0 < poll_interval_s < float("inf"):
            raise ValueError("Timeout and poll interval must be positive")
        if type(max_error_logs) is not int or max_error_logs < 0:
            raise ValueError("max_error_logs must be a nonnegative integer")
        if joint_clip_mode not in ("clip", "reject"):
            raise ValueError("Unknown joint_clip_mode")
        if type(joint_smooth_k) is not int or joint_smooth_k < 1 or not joint_smooth_k % 2:
            raise ValueError("joint_smooth_k must be a positive odd integer")
        if type(ramp_in_steps) is not int or ramp_in_steps < 0:
            raise ValueError("Invalid ramp_in_steps")
        if not all(np.isfinite(x) and x >= 0 for x in (joint_clip, first_step_max)):
            raise ValueError("Invalid motion limits")
        self.policy = policy
        self.clip = joint_clip
        self.reject = joint_clip_mode == "reject"
        self.k = joint_smooth_k
        self.ramp = ramp_in_steps
        self.first_max = first_step_max
        self.first_block = True
        self.enabled = False
        self.timeout = obs_timeout
        self.poll = poll_interval_s
        self.last_observation = time.monotonic()
        self.max_errors = max_error_logs
        self.failures = 0

    def _error(self, error):
        self.failures += 1
        if self.failures <= self.max_errors:
            logging.warning("Invalid native message: %s", error)

    def _switch(self, node):
        payload = node.take_inference()
        if payload is None:
            return
        try:
            enabled = decode_switch(payload)
        except ValueError as error:
            self._error(error)
            enabled = False
        if enabled and not self.enabled:
            self.policy.reset()
            self.first_block = True
        self.enabled = enabled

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
        if self.first_block:
            joint = ease_first_block(joint, qpos, c.n_arm, self.ramp, self.first_max)
            self.first_block = False
        return encode_action(self.policy.filter_grips(joint), header, c)

    def step(self, node):
        self._switch(node)
        payload = node.take_observation()
        if payload is None:
            if time.monotonic() - self.last_observation >= self.timeout:
                raise TimeoutError(f"No new observation for {self.timeout:g}s")
            return False
        self.last_observation = time.monotonic()
        if not self.enabled:
            return False
        action = self.infer(payload)
        self._switch(node)
        if action is None or not self.enabled:
            return False
        node.publish_action(action)
        return True

    def run(self, node):
        node.start()
        self.last_observation = time.monotonic()
        try:
            while True:
                if not self.step(node):
                    time.sleep(min(self.poll, self.timeout))
        finally:
            node.close()
