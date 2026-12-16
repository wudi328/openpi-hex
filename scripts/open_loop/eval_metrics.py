"""Compute per-episode statistics on canonical absolute actions."""

import numpy as np

GROUPS = {
    "arm": [*range(6), *range(7, 13)],
    "gripper": [6, 13],
    "total": list(range(14)),
    "left_arm": list(range(6)),
    "right_arm": list(range(7, 13)),
    "left_gripper": [6],
    "right_gripper": [13],
}


def episode_metrics(pred, gt):
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[-1] != 14 or not pred.size:
        raise ValueError(f"Expected matching nonempty (N,H,14): {pred.shape}, {gt.shape}")
    squared = np.square(pred.astype(np.float64) - gt)
    if not np.isfinite(squared).all():
        raise ValueError("Non-finite error")
    horizon = squared.shape[1]
    lengths = sorted({1, 4, 8, 10, 12, 15, horizon})
    result = {"joint_mse": squared.mean(axis=(0, 1)).tolist()}
    for name, indices in GROUPS.items():
        errors = squared[..., indices].mean(axis=2)
        frames = errors.mean(axis=1)
        result[name] = {
            "mean": float(frames.mean()),
            "peak": float(frames.max()),
            "frame_mse": frames.tolist(),
            "horizon_mse": errors.mean(axis=0).tolist(),
            "prefix_mse": {str(k): float(errors[:, :k].mean()) for k in lengths if k <= horizon},
        }
    return result


def aggregate(episodes):
    """Weight episodes equally, regardless of their number of valid windows."""
    result = {"joint_mse": np.mean([e["joint_mse"] for e in episodes], axis=0).tolist()}
    for name in GROUPS:
        groups = [episode[name] for episode in episodes]
        peaks = [g["peak"] for g in groups]
        result[name] = {
            "mean": float(np.mean([g["mean"] for g in groups])),
            "peak": float(np.mean(peaks)),
            "peak_max": max(peaks),
            "horizon_mse": np.mean([g["horizon_mse"] for g in groups], axis=0).tolist(),
            "prefix_mse": {k: float(np.mean([g["prefix_mse"][k] for g in groups])) for k in groups[0]["prefix_mse"]},
        }
    return result
