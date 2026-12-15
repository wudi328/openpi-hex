
import einops
import numpy as np

import openpi.transforms as transforms


def _parse_image(image: np.ndarray) -> np.ndarray:
    """将 LeRobot 的 CHW float 图像转换为 HWC uint8。"""
    image = np.asarray(image)

    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)

    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")

    return image


class FoldTowelInputs(transforms.DataTransformFn):
    """将双臂毛巾折叠数据转换为 PI0.5 输入格式。"""

    def __call__(self, data: dict) -> dict:
        images = data["images"]

        base_image = _parse_image(images["base_camera"])
        left_image = _parse_image(images["left_hand_camera"])
        right_image = _parse_image(images["right_hand_camera"])

        inputs = {
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_image,
                "right_wrist_0_rgb": right_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
            "state": np.asarray(data["state"]),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt

        return inputs


class FoldTowelOutputs(transforms.DataTransformFn):
    """将 PI0.5 输出的32维动作还原为机器人14维动作。"""

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        return {
            "actions": actions[..., :14],
        }
