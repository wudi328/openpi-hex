"""GPU smoke test: python -m scripts.open_loop.smoke_test --help."""

import argparse
import datetime as dt
from importlib import import_module
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from scripts.open_loop import eval_dataset
from scripts.open_loop import eval_metrics
from scripts.open_loop import eval_policy
from scripts.open_loop import eval_results

ROOT = Path(__file__).resolve().parents[2]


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


def run(args, report, output):
    report["stage"] = "environment"
    report["device"] = check_environment(args.checkpoint_dir)
    configs = import_module("openpi.training.config")

    report["stage"] = "config"
    config = configs.get_config(args.config_name)
    model = config.model
    if not isinstance(config.data, configs.LeRobotHexDataConfig) or not model.pi05:
        raise ValueError("Expected HEX pi0.5 configuration")
    horizon = model.action_horizon
    report.update(
        horizon=horizon,
        action_dim=model.action_dim,
        prompt=config.data.default_prompt,
        variants=[model.paligemma_variant, model.action_expert_variant],
    )
    print(report)
    report["stage"] = "dataset"
    dataset, data = eval_dataset.load_dataset(config, args.eval_repo_id, args.eval_root)
    episode = args.episode_id
    bounds = dataset.episode_data_index
    if not 0 <= episode < len(bounds["from"]):
        raise ValueError(f"Invalid episode: {episode}")
    length = int(bounds["to"][episode]) - int(bounds["from"][episode])
    frames = eval_dataset.smoke_frames(length, horizon, args.frames)
    report.update(repo_id=data.repo_id, fps=float(dataset.meta.fps), length=length, frames=frames)
    print(data.repo_id, length, frames)
    report["stage"] = "observation and HEX contract"
    samples = [eval_dataset.read_sample(dataset, data, config, episode, frame) for frame in frames]
    report["stage"] = "checkpoint"
    policy = eval_policy.load_policy(config, args.checkpoint_dir, args.num_steps)
    predictions = []
    timings = []
    for frame, (obs, state, target) in zip(frames, samples, strict=True):
        report["stage"] = f"inference frame {frame}"
        noise = eval_policy.make_noise(args.seed, episode, frame, model)
        start = time.perf_counter()
        pred = eval_policy.predict(policy, obs, noise)
        timings.append(time.perf_counter() - start)
        if not predictions:
            report["stage"] = "fixed noise reproducibility"
            repeat = eval_policy.predict(policy, obs, noise)
            report["repeat_max_diff"] = float(np.max(np.abs(pred - repeat)))
            np.testing.assert_allclose(pred, repeat, rtol=1e-5, atol=1e-5)
        predictions.append(pred)
        print(f"frame={frame}, noise={noise.shape}, prediction={pred.shape}, seconds={timings[-1]:.3f}")
        for h in sorted({0, (horizon - 1) // 2, horizon - 1}):
            print(f"h{h}: L1..L6 LG R1..R6 RG; columns: state, expert, prediction, difference")
            print(np.column_stack([state, target[h], pred[h], pred[h] - target[h]]).round(5))
    report["stage"] = "metrics and serialization"
    preds = np.stack(predictions)
    gt = np.stack([sample[2] for sample in samples])
    metrics = eval_metrics.episode_metrics(preds, gt)
    report.update(metrics=metrics, inference_seconds=timings)
    print("MSE:", {key: metrics[key]["mean"] for key in eval_metrics.GROUPS})
    eval_results.save_arrays(
        output / "smoke_predictions.npz",
        frame_indices=np.asarray(frames),
        state=np.stack([sample[1] for sample in samples]),
        pred_actions=preds,
        gt_actions=gt,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="pi05_hex_fold_towel")
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--eval-repo-id")
    parser.add_argument("--eval-root", type=eval_dataset.dataset_root, help="Local LeRobot dataset directory")
    parser.add_argument("--episode-id", type=int, required=True)
    parser.add_argument("--frames", type=lambda value: [int(t) for t in value.split(",")])
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    checkpoint = args.checkpoint_dir.resolve(strict=True)
    args.checkpoint_dir = checkpoint
    stamp = dt.datetime.now(dt.timezone(dt.timedelta(0))).strftime("%Y%m%dT%H%M%S%fZ")
    output = checkpoint.parent / "eval_checkpoints/smoke_test" / f"step_{checkpoint.name}" / stamp
    output.mkdir(parents=True)
    print("Smoke output:", output, flush=True)
    report = {**vars(args), "checkpoint_dir": str(checkpoint), "passed": False}
    path = output / "smoke_report.json"
    try:
        report["commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
        run(args, report, output)
        report.update(passed=True, stage="complete")
        eval_results.save_report(path, report)
    except Exception:
        report.update(passed=False, error=traceback.format_exc())
        eval_results.save_report(path, report)
        raise
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
