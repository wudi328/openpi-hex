"""HEX bimanual (hex_bimanual) policy adapter.

数据集顺序 : [L1..L6, R1..R6, Lgrip, Rgrip]        (dim 12,13 = 夹爪)
pi0 顺序   : [L1..L6, Lgrip, R1..R6, Rgrip]        (dim 6,13  = 夹爪)
本文件负责：重排到 pi0 规范顺序 + 把夹爪换算到 [0,1] + 图像 CHW→HWC。
"""

import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms

# 数据集顺序 -> pi0 规范顺序
_TO_CANONICAL = [0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13]

# 夹爪实测物理行程（张开 -> 闭合）
GRIP_LO = 0.4185
GRIP_HI = 0.7002


def _to_canonical(x: np.ndarray) -> np.ndarray:
    return np.asarray(x)[..., _TO_CANONICAL]


def _grip_norm(x: np.ndarray) -> np.ndarray:
    """把 0.42~0.70 的物理开合度映射到 pi0 约定的 [0,1]（0=张开, 1=闭合）。"""
    return np.clip((x - GRIP_LO) / (GRIP_HI - GRIP_LO), 0.0, 1.0)


@dataclasses.dataclass(frozen=True)
class HexInputs(transforms.DataTransformFn):
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = (
        "base_camera", "left_hand_camera", "right_hand_camera",
    )

    def __call__(self, data: dict) -> dict:
        state = _to_canonical(data["state"])
        state[[6, 13]] = _grip_norm(state[[6, 13]])       # 重排后夹爪落在 6,13

        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"unexpected cameras: {tuple(in_images)}")

        def prep(img):
            img = np.asarray(img)
            if np.issubdtype(img.dtype, np.floating):
                img = (255 * img).astype(np.uint8)
            return einops.rearrange(img, "c h w -> h w c")

        base = prep(in_images["base_camera"])
        images = {"base_0_rgb": base}
        image_masks = {"base_0_rgb": np.True_}
        for dest, src in (("left_wrist_0_rgb", "left_hand_camera"),
                          ("right_wrist_0_rgb", "right_hand_camera")):
            if src in in_images:
                images[dest] = prep(in_images[src])
                image_masks[dest] = np.True_
            else:
                images[dest] = np.zeros_like(base)
                image_masks[dest] = np.False_

        inputs = {"image": images, "image_mask": image_masks, "state": state}

        if "actions" in data:
            actions = _to_canonical(data["actions"])
            actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0.0, 1.0)  # trigger
            inputs["actions"] = actions

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class HexOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :14])}
