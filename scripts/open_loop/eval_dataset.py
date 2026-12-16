"""Read unnormalized training windows; never feed labels to inference."""

import argparse
import dataclasses
from importlib import import_module
from pathlib import Path

import numpy as np


def smoke_frames(length, horizon, frames=None):
    last = length - horizon
    if horizon <= 0 or last < 0:
        raise ValueError(f"No complete window: {length=}, {horizon=}")
    selected = [0, last // 2, last] if frames is None else frames
    if not selected or any(t < 0 or t > last for t in selected):
        raise ValueError(f"Frame starts must be in [0, {last}]")
    return list(dict.fromkeys(selected))


def dataset_root(value):
    root = Path(value).expanduser().resolve()
    if not (root / "meta/info.json").is_file() or not (root / "data").is_dir():
        raise argparse.ArgumentTypeError(f"Expected meta/info.json and data/ under {root}")
    return str(root)


def load_dataset(config, repo_id, root=None):
    data = config.data.create(config.assets_dirs, config.model)
    horizon = config.model.action_horizon
    if root is not None:
        lerobot = import_module("lerobot.common.datasets.lerobot_dataset")
        root = Path(root)
        data = dataclasses.replace(data, repo_id=repo_id or root.name)
        meta = lerobot.LeRobotDatasetMetadata(data.repo_id, root=root)
        if not np.isfinite(meta.fps) or meta.fps <= 0:
            raise ValueError("Invalid dataset FPS")
        offsets = [t / meta.fps for t in range(horizon)]
        dataset = lerobot.LeRobotDataset(
            data.repo_id, root=root, delta_timestamps=dict.fromkeys(data.action_sequence_keys, offsets)
        )
    else:
        data_loader = import_module("openpi.training.data_loader")
        if repo_id:
            data = dataclasses.replace(data, repo_id=repo_id)
        dataset = data_loader.create_torch_dataset(data, horizon, config.model)
    if not np.isfinite(dataset.meta.fps) or dataset.meta.fps <= 0:
        raise ValueError("Invalid dataset FPS")
    return dataset, data


def checked_target(raw, target, horizon):
    raw = np.asarray(raw)
    if raw.shape != (horizon, 14) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid raw actions: {raw.shape}")
    expected = np.concatenate([raw[:, :6], raw[:, 12:13].clip(0, 1), raw[:, 6:12], raw[:, 13:].clip(0, 1)], axis=1)
    np.testing.assert_array_equal(target, expected)
    return target


def read_sample(dataset, data, config, episode, frame, *, verbose=True):
    transforms = import_module("openpi.transforms")
    hex_policy = import_module("openpi.policies.hex_policy")

    start = int(dataset.episode_data_index["from"][episode])
    end = int(dataset.episode_data_index["to"][episode])
    horizon = config.model.action_horizon
    smoke_frames(end - start, horizon, [frame])
    item = dataset[start + frame]
    if (int(item["episode_index"]), int(item["frame_index"])) != (episode, frame):
        raise ValueError("Dataset index does not match requested episode/frame")
    if np.asarray(item.get("action_is_pad", False)).any():
        raise ValueError("Padded expert window")
    packed = transforms.compose(data.repack_transforms.inputs)(item)
    images = {key: np.asarray(value) for key, value in packed["images"].items()}
    for key, image in images.items():
        if image.ndim != 3 or image.shape[0] != 3 or not np.isfinite(image).all():
            raise ValueError(f"Invalid CHW image: {key} {image.shape}")
        if image.dtype != np.uint8 and not (
            np.issubdtype(image.dtype, np.floating) and 0 <= image.min() <= image.max() <= 1
        ):
            raise ValueError(f"Unexpected image format: {key} {image.dtype}")
        if verbose:
            print(key, image.shape, image.dtype, image.min(), image.max())
    state = np.asarray(packed["state"])
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected finite 14-D HEX state")
    obs = {"images": images, "state": state, "prompt": config.data.default_prompt}
    raw = np.asarray(packed["actions"])
    canonical = hex_policy.HexInputs()({**obs, "actions": raw.copy()})
    target = checked_target(raw, canonical["actions"], horizon)
    delta = transforms.DeltaActions(transforms.make_bool_mask(6, -1, 6, -1))
    restore = transforms.AbsoluteActions(transforms.make_bool_mask(6, -1, 6, -1))
    restored = restore(delta({"state": canonical["state"], "actions": target.copy()}))
    np.testing.assert_allclose(restored["actions"], target, atol=1e-6)
    return obs, canonical["state"], target
