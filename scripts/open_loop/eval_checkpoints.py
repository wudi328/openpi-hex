"""Stream complete HEX windows and evaluate one or more checkpoints."""

import argparse
import csv
import dataclasses
import gc
import hashlib
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# --- Environment and CLI ---


def check_environment(checkpoint):
    openpi = import_module("openpi")

    print("Python:", sys.executable, "OpenPI:", openpi.__file__)
    if Path(openpi.__file__).resolve().parent != ROOT / "src/openpi":
        raise RuntimeError(f"Wrong OpenPI source; expected {ROOT}/src/openpi")
    if (checkpoint / "model.safetensors").is_file():
        torch = import_module("torch")

        if not torch.cuda.is_available():
            raise RuntimeError("Torch CUDA unavailable")
        return torch.cuda.get_device_name()
    if not (checkpoint / "params").is_dir():
        raise FileNotFoundError(checkpoint / "params")
    jax = import_module("jax")

    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected JAX GPU, got {jax.devices()}")
    return str(jax.devices())


def ids(text):
    values = [int(value) for value in text.split(",")]
    if min(values) < 0 or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Expected distinct nonnegative IDs")
    return sorted(values)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint-dir", type=Path)
    source.add_argument("--run-dir", type=Path)
    parser.add_argument("--steps", type=ids)
    parser.add_argument("--config-name", default="pi05_hex_fold_towel")
    parser.add_argument("--eval-repo-id")
    parser.add_argument("--eval-root", type=dataset_root, help="Local LeRobot dataset directory")
    parser.add_argument("--eval-episode-ids", type=ids, required=True)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.steps and not args.run_dir:
        parser.error("--steps requires --run-dir")
    if min(args.stride, args.num_steps) < 1 or args.seed < 0:
        parser.error("stride and num-steps must be positive; seed must be nonnegative")
    return args


# --- Checkpoint selection ---


def checkpoints(args):
    if args.checkpoint_dir:
        paths = [args.checkpoint_dir.resolve(strict=True)]
    else:
        root = args.run_dir.resolve(strict=True)
        paths = [p for p in root.iterdir() if p.is_dir() and p.name.isdecimal()]
        if args.steps:
            paths = [p for p in paths if int(p.name) in args.steps]
            if sorted(int(p.name) for p in paths) != args.steps:
                raise ValueError(f"Missing or ambiguous checkpoint steps: {args.steps}")
        paths.sort(key=lambda path: int(path.name))
    if not paths:
        raise ValueError("No numeric checkpoint directories found")
    for path in paths:
        if not (path / "assets").is_dir() or not ((path / "params").is_dir() or (path / "model.safetensors").is_file()):
            raise ValueError(f"Incomplete checkpoint: {path}")
    return paths


# --- Dataset and complete action windows ---


def checked_frames(length, horizon, selected):
    last = length - horizon
    if horizon <= 0 or last < 0:
        raise ValueError(f"No complete window: {length=}, {horizon=}")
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
    checked_frames(end - start, horizon, [frame])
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


def windows(dataset, episodes, horizon, stride):
    bounds = dataset.episode_data_index
    result = {}
    for episode in episodes:
        if not 0 <= episode < len(bounds["from"]):
            raise ValueError(f"Unknown episode {episode}")
        length = int(bounds["to"][episode]) - int(bounds["from"][episode])
        if length < horizon:
            raise ValueError(f"Episode {episode} shorter than horizon {horizon}")
        result[episode] = range(0, length - horizon + 1, stride)
    return result


# --- Policy loading and inference ---


def make_noise(seed, episode, frame, model):
    rng = np.random.default_rng([seed, episode, frame])
    return rng.standard_normal((model.action_horizon, model.action_dim), dtype=np.float32)


def load_policy(config, checkpoint, steps):
    policy_config = import_module("openpi.policies.policy_config")

    if steps <= 0 or not (checkpoint / "assets").is_dir():
        raise ValueError(f"Invalid sampling steps or missing assets: {steps}, {checkpoint}")
    return policy_config.create_trained_policy(config, checkpoint, sample_kwargs={"num_steps": steps})


def predict(policy, obs, noise):
    if "actions" in obs or "action" in obs:
        raise ValueError("Expert label in policy input")
    actions = np.asarray(policy.infer(obs, noise=noise)["actions"])
    if actions.shape != (len(noise), 14) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid prediction: {actions.shape}")
    return actions.astype(np.float32)


# --- Absolute action metrics ---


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


# --- Results and resume ---


def save_arrays(path, **arrays):
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        for key, value in arrays.items():
            if saved[key].dtype != value.dtype:
                raise ValueError(f"Changed dtype: {key}")
            np.testing.assert_array_equal(saved[key], value)


def save_report(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if json.loads(path.read_text(encoding="utf-8")) != report:
        raise ValueError("JSON round-trip failed")


def cached_metrics(path, frames, horizon):
    try:
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved["frame_indices"], frames) or saved["state"].shape != (len(frames), 14):
                return None
            pred, gt = saved["pred_actions"], saved["gt_actions"]
            if pred.shape != (len(frames), horizon, 14):
                return None
            return episode_metrics(pred, gt)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def write_summary(output, results):
    save_report(output / "eval_checkpoints.json", results)
    rows = []
    for step, metrics in results.items():
        row = {"step": step}
        for group in GROUPS:
            for key in ("mean", "peak", "peak_max"):
                row[f"{group}_{key}"] = metrics[group][key]
            for k, value in metrics[group]["prefix_mse"].items():
                row[f"{group}@{k}"] = value
        rows.append(row)
    with (output / "eval_checkpoints.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --- Single checkpoint evaluation ---


def evaluate_episode(policy, dataset, data, config, episode, frames, seed, step, *, verbose=True):
    model = config.model
    shape = (len(frames), model.action_horizon, 14)
    pred = np.empty(shape, dtype=np.float32)
    gt = np.empty_like(pred)
    states = np.empty((len(frames), 14), dtype=np.float32)
    for i, frame in enumerate(frames):
        if verbose and (i % 50 == 0 or i == len(frames) - 1):
            print(f"step={step} episode={episode} window={i + 1}/{len(frames)} frame={frame}", flush=True)
        obs, states[i], gt[i] = read_sample(dataset, data, config, episode, frame, verbose=False)
        noise = make_noise(seed, episode, frame, model)
        pred[i] = predict(policy, obs, noise)
    return pred, gt, states


def evaluate_step(args, checkpoint, output, dataset, data, config, plan):
    output.mkdir(exist_ok=True)
    policy = None
    episodes = {}
    model = config.model
    for episode, frames in plan.items():
        path = output / f"episode_{episode}.npz"
        key = str(episode)
        if args.resume and path.exists():
            cached = cached_metrics(path, frames, model.action_horizon)
            if cached is not None:
                print(f"Reuse {path}", flush=True)
                episodes[key] = cached
                continue
        if policy is None:
            policy = load_policy(config, checkpoint, args.num_steps)
        pred, gt, states = evaluate_episode(policy, dataset, data, config, episode, frames, args.seed, checkpoint.name)
        episodes[key] = episode_metrics(pred, gt)
        tmp = path.with_suffix(".tmp.npz")
        save_arrays(tmp, frame_indices=np.asarray(frames), state=states, pred_actions=pred, gt_actions=gt)
        tmp.replace(path)
    summary = aggregate(list(episodes.values()))
    save_report(output / "metrics.json", {"episodes": episodes, "summary": summary})
    return summary


# --- Multi-checkpoint evaluation ---


def main(argv=None):
    args = parse_args(argv)
    paths = checkpoints(args)
    devices = [check_environment(path) for path in paths]
    configs = import_module("openpi.training.config")
    config = configs.get_config(args.config_name)
    if not isinstance(config.data, configs.LeRobotHexDataConfig) or not config.model.pi05:
        raise ValueError("Expected HEX pi0.5 configuration")
    dataset, data = load_dataset(config, args.eval_repo_id, args.eval_root)
    plan = windows(dataset, args.eval_episode_ids, config.model.action_horizon, args.stride)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False
    ).stdout.strip()
    manifest = {
        "config": args.config_name,
        "repo_id": data.repo_id,
        "fps": float(dataset.meta.fps),
        "episode_ids": args.eval_episode_ids,
        "frames": {str(k): list(v) for k, v in plan.items()},
        "stride": args.stride,
        "seed": args.seed,
        "num_steps": args.num_steps,
        "horizon": config.model.action_horizon,
        "action_dim": config.model.action_dim,
        "prompt": config.data.default_prompt,
        "commit": commit,
        "devices": devices,
        "checkpoints": [str(p) for p in paths],
        "order": "hex_canonical",
    }
    if args.eval_root is not None:
        manifest["eval_root"] = args.eval_root
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    output = paths[0].parent / "eval_checkpoints" / digest
    print("Evaluation output:", output, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    save_report(output / "eval_config.json", manifest)
    results = {}
    for path in paths:
        results[path.name] = evaluate_step(args, path, output / f"step_{path.name}", dataset, data, config, plan)
        write_summary(output, results)
        print(path.name, {g: results[path.name][g]["mean"] for g in ("arm", "gripper", "total")})
        gc.collect()


if __name__ == "__main__":
    main()
