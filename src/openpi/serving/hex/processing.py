"""Joint smoothing, first-block limits and gripper hysteresis for native HEX actions."""

from collections import deque

import numpy as np


class GripperProcessor:
    """Use separate open/close thresholds and a cooldown measured in control steps."""

    def __init__(self, control_freq=30.0, close_th=0.75, open_th=0.25, min_interval_s=0.6, log_size=4096):
        if not 0 <= open_th < close_th <= 1:
            raise ValueError("Expected 0 <= open_th < close_th <= 1")
        self.open_th = float(open_th)
        self.close_th = float(close_th)
        self.cooldown = max(1, round(float(min_interval_s) * control_freq))
        self.raw_log = deque(maxlen=int(log_size))
        self.reset()

    def reset(self):
        self.closed = False
        self.since = self.cooldown
        self.raw_log.clear()

    def step(self, raw):
        raw = float(raw)
        self.raw_log.append(raw)
        self.since += 1
        flip = raw < self.open_th if self.closed else raw > self.close_th
        if flip and self.since >= self.cooldown:
            self.closed = not self.closed
            self.since = 0
        return float(self.closed)

    def process_block(self, block, n_arm):
        out = block.copy()
        for row in out:
            row[n_arm:] = self.step(row[n_arm:].mean())
        return out


def smooth(joint, n_arm, k):
    """Average arm targets only, truncating at the start and repeating the final row."""
    n = len(joint)
    half = min(k, n if n % 2 else n - 1) // 2
    if not half:
        return joint
    result = joint.copy()
    arm = np.pad(joint[:, :n_arm], ((0, half), (0, 0)), mode="edge")
    for i in range(n):
        result[i, :n_arm] = arm[max(0, i - half) : i + half + 1].mean(axis=0, dtype=np.float64)
    return result


def ease_first_block(joint, qpos, n_arm, ramp_steps, first_step_max):
    """Decay the initial offset, then shift the entire block for any residual excess."""
    if not ramp_steps and not first_step_max:
        return joint
    out = joint.astype(np.float64)
    arm = out[:, :n_arm]
    current = qpos[:n_arm]
    shift = current - arm[0]
    if ramp_steps and np.abs(shift).max() > 1e-9:
        decay = np.maximum(0.0, 1.0 - np.arange(len(out))[:, None] / ramp_steps)
        arm += shift * decay
    if first_step_max:
        delta = arm[0] - current
        over = delta - np.clip(delta, -first_step_max, first_step_max)
        if np.abs(over).max() > 1e-9:
            arm -= over
    return out
