"""Stream complete HEX windows and evaluate one or more checkpoints."""

import argparse
import csv
import gc
import hashlib
from importlib import import_module
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

from scripts.open_loop import eval_dataset
from scripts.open_loop import eval_metrics
from scripts.open_loop import eval_policy
from scripts.open_loop import eval_results
from scripts.open_loop.smoke_test import ROOT
from scripts.open_loop.smoke_test import check_environment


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
    parser.add_argument("--eval-root", type=eval_dataset.dataset_root, help="Local LeRobot dataset directory")
    parser.add_argument("--eval-episode-ids", type=ids, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.steps and not args.run_dir:
        parser.error("--steps requires --run-dir")
    if min(args.stride, args.num_steps) < 1 or args.seed < 0:
        parser.error("stride and num-steps must be positive; seed must be nonnegative")
    return args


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


def cached_metrics(path, frames, horizon):
    try:
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved["frame_indices"], frames) or saved["state"].shape != (len(frames), 14):
                return None
            pred, gt = saved["pred_actions"], saved["gt_actions"]
            if pred.shape != (len(frames), horizon, 14):
                return None
            return eval_metrics.episode_metrics(pred, gt)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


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
            policy = eval_policy.load_policy(config, checkpoint, args.num_steps)
        shape = (len(frames), model.action_horizon, 14)
        pred = np.empty(shape, dtype=np.float32)
        gt = np.empty_like(pred)
        states = np.empty((len(frames), 14), dtype=np.float32)
        for i, frame in enumerate(frames):
            if i % 50 == 0 or i == len(frames) - 1:
                print(
                    f"step={checkpoint.name} episode={episode} window={i + 1}/{len(frames)} frame={frame}", flush=True
                )
            obs, states[i], gt[i] = eval_dataset.read_sample(dataset, data, config, episode, frame, verbose=False)
            noise = eval_policy.make_noise(args.seed, episode, frame, model)
            pred[i] = eval_policy.predict(policy, obs, noise)
        episodes[key] = eval_metrics.episode_metrics(pred, gt)
        tmp = path.with_suffix(".tmp.npz")
        eval_results.save_arrays(tmp, frame_indices=np.asarray(frames), state=states, pred_actions=pred, gt_actions=gt)
        tmp.replace(path)
    summary = eval_metrics.aggregate(list(episodes.values()))
    eval_results.save_report(output / "metrics.json", {"episodes": episodes, "summary": summary})
    return summary


def write_summary(output, results):
    eval_results.save_report(output / "eval_checkpoints.json", results)
    rows = []
    for step, metrics in results.items():
        row = {"step": step}
        for group in eval_metrics.GROUPS:
            for key in ("mean", "peak", "peak_max"):
                row[f"{group}_{key}"] = metrics[group][key]
            for k, value in metrics[group]["prefix_mse"].items():
                row[f"{group}@{k}"] = value
        rows.append(row)
    with (output / "eval_checkpoints.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    paths = checkpoints(args)
    devices = [check_environment(path) for path in paths]
    configs = import_module("openpi.training.config")
    config = configs.get_config(args.config_name)
    if not isinstance(config.data, configs.LeRobotHexDataConfig) or not config.model.pi05:
        raise ValueError("Expected HEX pi0.5 configuration")
    dataset, data = eval_dataset.load_dataset(config, args.eval_repo_id, args.eval_root)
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
    eval_results.save_report(output / "eval_config.json", manifest)
    results = {}
    for path in paths:
        results[path.name] = evaluate_step(args, path, output / f"step_{path.name}", dataset, data, config, plan)
        write_summary(output, results)
        print(path.name, {g: results[path.name][g]["mean"] for g in ("arm", "gripper", "total")})
        gc.collect()


if __name__ == "__main__":
    main()
