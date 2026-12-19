"""Single-process JAX HEX validation and inference-only Best retention."""

import csv
from importlib import import_module
import json
import logging
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

from . import eval_checkpoints as loop

EPISODES = 30
HORIZON = 16
SEED = 42
NUM_STEPS = 10


def training_policy(state, data):
    """Use the same params as checkpoints._split_params and the standalone policy transforms."""
    nnx = import_module("flax.nnx")
    jax = import_module("jax")
    jnp = import_module("jax.numpy")
    transforms = import_module("openpi.transforms")
    policy = import_module("openpi.policies.policy")

    params = state.params if state.ema_params is None else state.ema_params
    params = jax.tree.map(lambda x: x.astype(jnp.bfloat16), params)
    model = nnx.merge(state.model_def, params)
    model.eval()
    return policy.Policy(
        model,
        transforms=[
            *data.data_transforms.inputs,
            transforms.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
            *data.model_transforms.inputs,
        ],
        output_transforms=[
            *data.model_transforms.outputs,
            transforms.Unnormalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
            *data.data_transforms.outputs,
        ],
        sample_kwargs={"num_steps": NUM_STEPS},
    )


def validate_dataset(config, root):
    lerobot = import_module("lerobot.common.datasets.lerobot_dataset")
    train_root = Path(lerobot.LeRobotDatasetMetadata(config.data.repo_id).root).resolve()
    if root == train_root or config.checkpoint_dir in root.parents or root == config.checkpoint_dir:
        raise ValueError("Use a separate evaluation dataset outside the checkpoint directory")
    return loop.load_dataset(config, None, root)


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    loop.save_report(tmp, value)
    tmp.replace(path)


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class TrainEvaluator:
    def __init__(self, config):
        if not config.eval_root or config.model.action_horizon != HORIZON or config.eval_stride < 1:
            raise ValueError("Expected --eval-root, horizon 16 and a positive stride")
        arm, grip = config.eval_arm_weight, config.eval_gripper_weight
        if min(arm, grip) < 0 or not math.isclose(arm + grip, 1.0):
            raise ValueError("Evaluation weights must be nonnegative and sum to 1")
        root = Path(loop.dataset_root(config.eval_root))
        self.config = config
        self.dataset, self.data = validate_dataset(config, root)
        if self.data.norm_stats is None or not self.data.asset_id:
            raise ValueError("Missing training normalization statistics or asset ID")
        count = len(self.dataset.episode_data_index["from"])
        if count != EPISODES:
            raise ValueError(f"Expected {EPISODES} episodes, found {count}")
        self.plan = loop.windows(self.dataset, range(count), HORIZON, config.eval_stride)
        self.run = config.checkpoint_dir
        self.output = self.run / "open_loop"
        self.best = self.run / "best"
        self.snapshots = self.output / ".snapshots"
        self.manifest = {
            "config": config.name,
            "root": str(root),
            "prompt": config.data.default_prompt,
            "frames": {str(k): list(v) for k, v in self.plan.items()},
            "horizon": HORIZON,
            "stride": config.eval_stride,
            "seed": SEED,
            "num_steps": NUM_STEPS,
            "arm_weight": arm,
            "gripper_weight": grip,
        }

    def initialize(self, *, require_best_at: int | None = None):
        if require_best_at is not None and not self.best.is_symlink():
            raise ValueError("Missing historical Best; check the original experiment directory")
        self.snapshots.mkdir(parents=True, exist_ok=True)
        manifest = self.output / "eval_config.json"
        if manifest.exists() and json.loads(manifest.read_text()) != self.manifest:
            raise ValueError("Evaluation configuration changed; use a new experiment")
        if self.best.exists() or self.best.is_symlink():
            if not manifest.exists() or not self.best.is_symlink() or not (self.best / "params").is_dir():
                raise ValueError("Unmanaged or incomplete Best checkpoint")
            self.record = json.loads((self.best / "best_metrics.json").read_text())
        else:
            self.record = None
        history = self.output / "eval_history.json"
        self.history = json.loads(history.read_text()) if history.exists() else []
        if self.history and not self.record:
            raise ValueError("Missing Best for existing evaluation history")
        if require_best_at is not None:
            self.validate_history(require_best_at)
        save_json(manifest, self.manifest)
        self.cleanup()
        logging.info(
            "Open-loop eval: %s, %d episodes, %d windows",
            self.manifest["root"],
            len(self.plan),
            sum(map(len, self.plan.values())),
        )

    def validate_history(self, latest: int):
        """Check the historical minimum before any snapshot cleanup or new evaluation."""
        if not self.history or not (self.best / "assets").is_dir() or not any((self.best / "params").iterdir()):
            raise ValueError("Incomplete historical Best or evaluation history")
        if any(not math.isfinite(row["loss"]) or row["step"] > latest for row in self.history):
            raise ValueError("Invalid evaluation history for Latest")
        minimum = min(self.history, key=lambda row: row["loss"])
        step, loss = self.record["step"], self.record["loss"]
        # Promotion is atomic but precedes writing eval_history.json. Latest may need re-evaluation.
        pending = step == latest and self.history[-1]["step"] < latest and loss < minimum["loss"]
        if not math.isfinite(loss) or (not pending and (step, loss) != (minimum["step"], minimum["loss"])):
            raise ValueError("Historical Best does not match evaluation history")
        logging.info("[Best] Restored step %d | Loss: %.6f | Evaluations: %d", step, loss, len(self.history))

    def cleanup(self):
        for directory in self.snapshots.glob("best-*"):
            if directory.is_dir() and directory.resolve() != self.best.resolve():
                shutil.rmtree(directory)

    def completed(self, step):
        return bool(self.history and self.history[-1]["step"] == step)

    def promote(self, row):
        # Hard links survive Orbax deleting Latest. Switch the relative symlink only after staging succeeds.
        source = self.run / str(row["step"])
        stage = Path(tempfile.mkdtemp(prefix="best-", dir=self.snapshots))
        pending = self.output / ".pending"
        try:
            for name in ("params", "assets"):
                shutil.copytree(source / name, stage / name, copy_function=link_or_copy)
            save_json(stage / "best_metrics.json", row)
            pending.unlink(missing_ok=True)
            pending.symlink_to(stage.relative_to(self.run), target_is_directory=True)
            pending.replace(self.best)
            self.record = row
        finally:
            self.cleanup()

    def evaluate(self, state, step):
        started = time.perf_counter()
        logging.info("[OpenLoop] Step %d | Episodes: %d | Stride: %d", step, EPISODES, self.config.eval_stride)
        policy = training_policy(state, self.data)
        episodes = {}
        for episode, frames in self.plan.items():
            pred, gt, _ = loop.evaluate_episode(
                policy, self.dataset, self.data, self.config, episode, frames, SEED, step, verbose=False
            )
            episodes[str(episode)] = loop.episode_metrics(pred, gt)
            if len(episodes) % 10 == 0:
                logging.info("[OpenLoop] Progress: %d/%d", len(episodes), EPISODES)
        summary = loop.aggregate(list(episodes.values()))
        arm, grip = summary["arm"]["mean"], summary["gripper"]["mean"]
        loss = self.config.eval_arm_weight * arm + self.config.eval_gripper_weight * grip
        if not math.isfinite(loss) or len(episodes) != EPISODES:
            raise ValueError("Invalid or incomplete open-loop evaluation")
        details = self.output / "episode_metrics"
        details.mkdir(exist_ok=True)
        save_json(details / f"step_{step}.json", {"episodes": episodes, "summary": summary})
        row = {"step": step, "arm_mse": arm, "gripper_mse": grip, "loss": loss}
        improved = not self.record or loss < self.record["loss"]
        if improved:
            self.promote(row)
        row = {**row, "best_step": self.record["step"], "best_loss": self.record["loss"]}
        self.history.append(row)
        tmp = self.output / "eval_history.csv.tmp"
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(self.history)
        tmp.replace(self.output / "eval_history.csv")
        save_json(self.output / "eval_history.json", self.history)
        logging.info(
            "[OpenLoop] Step %d | Arm MSE: %.6f | Gripper MSE: %.6f | Eval Loss: %.6f | Time: %.2fs\n"
            "[Best] %s | Best Step: %d | Best Loss: %.6f",
            step,
            arm,
            grip,
            loss,
            time.perf_counter() - started,
            "Updated" if improved else "No improvement",
            row["best_step"],
            row["best_loss"],
        )
        return row
