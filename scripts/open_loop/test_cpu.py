"""CPU-only tests for open-loop evaluation, including the mocked CLI."""

import csv
import dataclasses
import json
import os
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.open_loop import eval_checkpoints as cli
from scripts.open_loop import smoke_test
from scripts.open_loop import train_eval

# Core evaluation components


def test_windows():
    assert smoke_test.smoke_frames(300, 16) == [0, 142, 284]
    assert smoke_test.smoke_frames(16, 16) == [0]
    with pytest.raises(ValueError, match="complete window"):
        smoke_test.smoke_frames(15, 16)
    with pytest.raises(ValueError, match="Frame starts"):
        smoke_test.smoke_frames(300, 16, [285])


def test_canonical_contract():
    raw = np.arange(14)[None, :]
    expected = np.array([[0, 1, 2, 3, 4, 5, 1, 6, 7, 8, 9, 10, 11, 1]])
    cli.checked_target(raw, expected, 1)
    with pytest.raises(AssertionError):
        cli.checked_target(raw, raw, 1)


def test_groups():
    gt = np.zeros((3, 16, 14))
    pred = gt.copy()
    assert cli.episode_metrics(pred, gt)["total"]["peak"] == 0
    pred[..., 6] = 1
    result = cli.episode_metrics(pred, gt)
    assert result["arm"]["mean"] == result["right_gripper"]["mean"] == 0
    assert result["left_gripper"]["mean"] == 1
    assert result["gripper"]["mean"] == 0.5
    assert result["total"]["mean"] == pytest.approx(1 / 14)


def test_horizon():
    gt = np.zeros((2, 16, 14))
    pred = gt.copy()
    pred[0, 5, :] = 2
    result = cli.episode_metrics(pred, gt)["total"]
    assert result["horizon_mse"][5] == 2
    assert result["prefix_mse"]["4"] == 0
    assert result["prefix_mse"]["8"] == 0.25
    assert result["peak"] == 0.25
    with pytest.raises(ValueError, match="matching"):
        cli.episode_metrics(pred, gt[:1])


def test_noise_and_policy():
    model = SimpleNamespace(action_horizon=16, action_dim=32)
    noise = cli.make_noise(42, 6, 1, model)
    np.testing.assert_array_equal(noise, cli.make_noise(42, 6, 1, model))
    assert not np.array_equal(noise, cli.make_noise(42, 6, 2, model))
    policy = SimpleNamespace(infer=lambda obs, noise: {"actions": noise[:, :14]})
    assert cli.predict(policy, {}, noise).shape == (16, 14)
    with pytest.raises(ValueError, match="label"):
        cli.predict(policy, {"actions": noise}, noise)


def test_roundtrip(tmp_path):
    pred = np.ones((2, 16, 14), dtype=np.float32)
    cli.save_arrays(tmp_path / "pred.npz", pred=pred)
    cli.save_report(tmp_path / "metrics.json", cli.episode_metrics(pred, pred))


# Analytical errors on complete 16-step windows


def test_arm_and_gripper_offsets():
    gt = np.zeros((2, 16, 14))
    pred = gt.copy()
    pred[..., :6] = pred[..., 7:13] = 0.1
    metrics = cli.episode_metrics(pred, gt)
    assert metrics["arm"]["mean"] == pytest.approx(0.01)
    assert metrics["gripper"]["mean"] == 0
    assert metrics["total"]["mean"] == pytest.approx(0.12 / 14)
    pred.fill(0)
    pred[..., 6] = 0.5
    metrics = cli.episode_metrics(pred, gt)
    assert metrics["left_gripper"]["mean"] == 0.25
    assert metrics["right_gripper"]["mean"] == metrics["arm"]["mean"] == 0
    assert metrics["gripper"]["mean"] == 0.125
    assert metrics["total"]["mean"] == pytest.approx(0.25 / 14)


def test_increasing_horizon_error():
    gt = np.zeros((2, 16, 14))
    result = cli.episode_metrics(gt + np.arange(16)[:, None] / 100, gt)["total"]
    np.testing.assert_allclose(result["horizon_mse"], np.arange(16) ** 2 / 10000)
    for k in (1, 4, 8, 10, 12, 15, 16):
        assert result["prefix_mse"][str(k)] == pytest.approx((k - 1) * (2 * k - 1) / 60000)


def test_window_boundaries_and_shift():
    dataset = SimpleNamespace(episode_data_index={"from": [0, 16, 33], "to": [16, 33, 48]})
    assert cli.windows(dataset, [0, 1], 16, 1) == {0: range(1), 1: range(2)}
    with pytest.raises(ValueError, match="shorter"):
        cli.windows(dataset, [2], 16, 1)
    with pytest.raises(ValueError, match="Unknown episode"):
        cli.windows(dataset, [3], 16, 1)
    actions = _trajectory(0, 100)
    errors = cli.episode_metrics(actions[None, 1:17], actions[None, :16])
    assert errors["arm"]["mean"] == pytest.approx(1e-6)


# Full CLI with synthetic trajectories and an independent observation-only policy

_LENGTHS = (100, 200, 300)
_OFFSETS = {"1000": 0.20, "2000": 0.10, "3000": 0.05, "4000": 0.0}


def _trajectory(episode, length):
    ticks = np.arange(length)[:, None]
    values = (100 * episode + ticks + 10 * np.arange(14)) / 1000
    values[:, 6] = (ticks[:, 0] // 7) % 2
    values[:, 13] = (ticks[:, 0] // 11) % 2
    return values


class _MockPolicy:
    def __init__(self, step, calls):
        self.step = step
        self.calls = calls

    def infer(self, obs, *, noise):
        assert set(obs) == {"episode", "frame"}
        e, t = obs["episode"], obs["frame"]
        self.calls.append((self.step, e, t))
        expected_noise = np.random.default_rng([42, e, t]).standard_normal((16, 32), dtype=np.float32)
        np.testing.assert_array_equal(noise, expected_noise)
        # Reconstruct future actions from the clock, never from the dataset or labels.
        times = np.arange(t, t + 16)
        actions = e / 10 + times[:, None] / 1000 + np.arange(14) / 100
        actions[:, 6] = times % 14 >= 7
        actions[:, 13] = times % 22 >= 11
        return {"actions": actions + _OFFSETS[self.step]}


def _check_artifacts(output, step, trajectories, row, summary):
    folder = output / f"step_{step}"
    report = json.loads((folder / "metrics.json").read_text())
    assert report["summary"] == summary
    offset = _OFFSETS[step]
    means = []
    for episode, (actions, count) in enumerate(zip(trajectories, (85, 185, 285), strict=True)):
        with np.load(folder / f"episode_{episode}.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["frame_indices"], np.arange(count))
            np.testing.assert_array_equal(saved["state"], actions[:count].astype(np.float32))
            gt, pred = saved["gt_actions"], saved["pred_actions"]
        expected = actions[np.arange(count)[:, None] + np.arange(16)]
        np.testing.assert_array_equal(gt, expected.astype(np.float32))
        np.testing.assert_array_equal(pred, (expected + offset).astype(np.float32))
        squared = (pred.astype(np.float64) - gt) ** 2
        metrics = report["episodes"][str(episode)]
        np.testing.assert_allclose(metrics["joint_mse"], squared.mean(axis=(0, 1)))
        frames = squared.mean(axis=(1, 2))
        np.testing.assert_allclose(metrics["total"]["frame_mse"], frames)
        assert metrics["total"]["mean"] == pytest.approx(frames.mean())
        assert metrics["total"]["peak"] == pytest.approx(frames.max())
        means.append(frames.mean())
    assert summary["total"]["mean"] == pytest.approx(np.mean(means))
    for group in ("arm", "gripper", "total", "left_arm", "right_arm", "left_gripper", "right_gripper"):
        for key in ("mean", "peak", "peak_max"):
            assert summary[group][key] == pytest.approx(offset**2, rel=5e-6)
            assert float(row[f"{group}_{key}"]) == summary[group][key]
        np.testing.assert_allclose(summary[group]["horizon_mse"], np.full(16, offset**2), rtol=5e-6)
        for k, value in summary[group]["prefix_mse"].items():
            assert value == pytest.approx(offset**2, rel=5e-6)
            assert float(row[f"{group}@{k}"]) == value


def test_full_mock_evaluation(tmp_path, monkeypatch):
    for step in _OFFSETS:
        for folder in ("params", "assets"):
            (tmp_path / step / folder).mkdir(parents=True)
    trajectories = [_trajectory(e, length) for e, length in enumerate(_LENGTHS)]
    data = SimpleNamespace(repo_id="synthetic", default_prompt="fold")
    config = SimpleNamespace(data=data, model=SimpleNamespace(action_horizon=16, action_dim=32, pi05=True))
    dataset = SimpleNamespace(
        meta=SimpleNamespace(fps=30), episode_data_index={"from": [0, 100, 300], "to": [100, 300, 600]}
    )
    configs = SimpleNamespace(get_config=lambda name: config, LeRobotHexDataConfig=SimpleNamespace)
    calls = []

    def sample(dataset, data, config, episode, frame, *, verbose):
        actions = trajectories[episode]
        return {"episode": episode, "frame": frame}, actions[frame], actions[frame : frame + 16]

    monkeypatch.setattr(cli, "import_module", lambda name: configs)
    monkeypatch.setattr(cli, "check_environment", lambda path: "mock-cpu")
    monkeypatch.setattr(cli, "load_dataset", lambda config, repo, root: (dataset, data))
    monkeypatch.setattr(cli, "read_sample", sample)
    monkeypatch.setattr(cli, "load_policy", lambda config, path, steps: _MockPolicy(path.name, calls))
    cli.main(["--run-dir", str(tmp_path), "--eval-episode-ids", "0,1,2", "--stride", "1"])
    counts = (85, 185, 285)
    assert calls == [(step, e, t) for step in _OFFSETS for e, n in enumerate(counts) for t in range(n)]
    (output,) = (tmp_path / "eval_checkpoints").iterdir()
    manifest = json.loads((output / "eval_config.json").read_text())
    assert manifest["frames"] == {str(e): list(range(n)) for e, n in enumerate(counts)}
    summary = json.loads((output / "eval_checkpoints.json").read_text())
    with (output / "eval_checkpoints.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["step"] for row in rows] == list(summary) == list(_OFFSETS)
    for row in rows:
        step = row["step"]
        _check_artifacts(output, step, trajectories, row, summary[step])
        print(f"step={step} expected={_OFFSETS[step] ** 2:.6f} actual={summary[step]['total']['mean']:.6f}")


# CLI integration and dataset selection


def test_stream_resume_and_equal_weight(tmp_path, monkeypatch):
    for step in [100, 20, 5]:
        for folder in ["params", "assets"]:
            (tmp_path / str(step) / folder).mkdir(parents=True)
    args = ["--run-dir", str(tmp_path), "--eval-episode-ids", "0,1", "--stride", "2", "--steps", "100,20"]
    assert [p.name for p in cli.checkpoints(cli.parse_args(args))] == ["20", "100"]
    data = SimpleNamespace(repo_id="test", default_prompt="fold")
    config = SimpleNamespace(data=data, model=SimpleNamespace(action_horizon=4, action_dim=32, pi05=True))
    dataset = SimpleNamespace(meta=SimpleNamespace(fps=30), episode_data_index={"from": [0, 4], "to": [4, 13]})
    configs = SimpleNamespace(get_config=lambda name: config, LeRobotHexDataConfig=SimpleNamespace)
    monkeypatch.setattr(cli, "import_module", lambda name: configs)
    monkeypatch.setattr(cli, "check_environment", lambda path: "gpu")
    monkeypatch.setattr(cli, "load_dataset", lambda config, repo, root: (dataset, data))
    loads = []
    calls = []

    def load(config, checkpoint, steps):
        loads.append(checkpoint.name)
        return SimpleNamespace(infer=lambda obs, noise: {"actions": np.full((4, 14), obs["value"])})

    def sample(dataset, data, config, episode, frame, *, verbose):
        calls.append((episode, frame))
        return {"value": episode}, np.zeros(14), np.zeros((4, 14))

    monkeypatch.setattr(cli, "load_policy", load)
    monkeypatch.setattr(cli, "read_sample", sample)
    cli.main(args)
    assert calls == [(0, 0), (1, 0), (1, 2), (1, 4)] * 2
    output = next((tmp_path / "eval_checkpoints").iterdir())
    summary = json.loads((output / "eval_checkpoints.json").read_text())
    assert summary["20"]["arm"]["mean"] == 0.5
    assert summary["20"]["arm"]["peak_max"] == 1
    with (output / "eval_checkpoints.csv").open() as stream:
        assert [row["step"] for row in csv.DictReader(stream)] == ["20", "100"]
    cli.main([*args, "--resume"])
    assert loads == ["20", "100"]
    (output / "step_20/episode_0.npz").write_bytes(b"invalid")
    cli.main([*args, "--resume"])
    assert loads == ["20", "100", "20"]
    assert len(calls) == 9
    cli.main([*args, "--resume", "--seed", "99"])
    assert len(calls) == 17
    for name in ("first", "second"):
        root = tmp_path / name
        (root / "meta").mkdir(parents=True)
        (root / "meta/info.json").write_text("{}")
        (root / "data").mkdir()
        cli.main([*args, "--resume", "--eval-root", str(root)])
    assert len(calls) == 33
    reports = (tmp_path / "eval_checkpoints").glob("*/eval_config.json")
    roots = {json.loads(path.read_text()).get("eval_root") for path in reports}
    assert roots == {None, str(tmp_path / "first"), str(tmp_path / "second")}


@pytest.mark.parametrize("repo_id", [None, "custom"])
def test_local_dataset(tmp_path, monkeypatch, repo_id):
    @dataclasses.dataclass
    class Data:
        repo_id: str = "train"
        action_sequence_keys: tuple[str, ...] = ("action",)

    config = SimpleNamespace(
        data=SimpleNamespace(create=lambda dirs, model: Data()), assets_dirs=[], model=SimpleNamespace(action_horizon=3)
    )
    meta = SimpleNamespace(fps=20)
    calls = []

    def metadata(repo, *, root):
        calls.append((repo, root))
        return meta

    def dataset(repo, *, root, delta_timestamps):
        calls.append((repo, root))
        assert delta_timestamps == {"action": [0, 0.05, 0.1]}
        return SimpleNamespace(meta=meta)

    module = SimpleNamespace(LeRobotDatasetMetadata=metadata, LeRobotDataset=dataset)
    monkeypatch.setattr(cli, "import_module", lambda name: module)
    _, data = cli.load_dataset(config, repo_id, str(tmp_path))
    assert data.repo_id == (repo_id or tmp_path.name)
    assert calls == [(data.repo_id, tmp_path)] * 2


# Optional real LeRobot data: use unwindowed rows as the independent reference.


def test_real_dataset_alignment_and_inference(tmp_path, monkeypatch):
    root = os.environ.get("OPEN_LOOP_EVAL_ROOT")
    if not root:
        pytest.skip("Set OPEN_LOOP_EVAL_ROOT to a local HEX LeRobot dataset")
    root = cli.dataset_root(root)
    config = cli.import_module("openpi.training.config").get_config("pi05_hex_fold_towel")
    dataset, data = cli.load_dataset(config, None, root)
    episode = int(os.environ.get("OPEN_LOOP_EPISODE", "0"))
    horizon = config.model.action_horizon
    windows = cli.windows(dataset, [episode], horizon, 1)[episode]
    assert len(windows) >= 2, "Choose an episode with at least two complete windows"
    frames = sorted({0, 1, windows[-1] // 2, windows[-1]})
    start = int(dataset.episode_data_index["from"][episode])
    indices = [0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13]
    references = []
    states = []
    for frame in frames:
        rows = [dataset.hf_dataset[start + frame + h] for h in range(horizon)]
        for h, row in enumerate(rows):
            assert (int(row["episode_index"]), int(row["frame_index"])) == (episode, frame + h)
        actions = np.stack([np.asarray(row["action"]) for row in rows])[:, indices]
        actions[:, [6, 13]] = actions[:, [6, 13]].clip(0, 1)
        references.append(actions)
        state = np.asarray(rows[0]["observation.state"])[indices]
        state[[6, 13]] = ((state[[6, 13]] - 0.4185) / (0.7002 - 0.4185)).clip(0, 1)
        states.append(state)

    def infer(obs, *, noise):
        assert set(obs["images"]) == {"base_camera", "left_hand_camera", "right_hand_camera"}
        assert noise.shape == (horizon, config.model.action_dim)
        return {"actions": np.zeros((horizon, 14), dtype=np.float32)}

    monkeypatch.setattr(cli, "load_policy", lambda config, path, steps: SimpleNamespace(infer=infer))
    args = SimpleNamespace(resume=False, num_steps=10, seed=42)
    result = cli.evaluate_step(args, tmp_path, tmp_path / "out", dataset, data, config, {episode: frames})
    with np.load(tmp_path / f"out/episode_{episode}.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["frame_indices"], frames)
        np.testing.assert_allclose(saved["state"], states, atol=1e-6)
        np.testing.assert_allclose(saved["gt_actions"], references, atol=1e-6)
        np.testing.assert_array_equal(saved["gt_actions"][0, 1:], saved["gt_actions"][1, :-1])
        np.testing.assert_array_equal(saved["pred_actions"], np.zeros_like(references))
    expected = np.square(np.asarray(references, dtype=np.float64)).mean()
    assert result["total"]["mean"] == pytest.approx(expected)


def test_invalid_selection(tmp_path):
    with pytest.raises(SystemExit):
        cli.parse_args(["--run-dir", str(tmp_path), "--eval-episode-ids", "1", "--eval-root", str(tmp_path)])
    args = cli.parse_args(["--run-dir", str(tmp_path), "--steps", "10", "--eval-episode-ids", "1"])
    with pytest.raises(ValueError, match="Missing"):
        cli.checkpoints(args)
    with pytest.raises(SystemExit):
        cli.parse_args(["--run-dir", str(tmp_path), "--eval-episode-ids", "1", "--stride", "0"])


def test_train_eval(tmp_path, monkeypatch, capsys, caplog):
    caplog.set_level("INFO")
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text("{}")
    (tmp_path / "data").mkdir()
    run = tmp_path / "run"
    config = SimpleNamespace(
        name="hex",
        checkpoint_dir=run,
        eval_root=str(tmp_path),
        eval_stride=16,
        eval_arm_weight=0.9,
        eval_gripper_weight=0.1,
        model=SimpleNamespace(action_horizon=16, action_dim=32),
        data=SimpleNamespace(default_prompt="fold"),
    )
    bounds = {"from": [0] * 30, "to": [47] + [16] * 29}
    dataset = SimpleNamespace(episode_data_index=bounds)
    data = SimpleNamespace(norm_stats={}, asset_id="train")
    monkeypatch.setattr(train_eval, "validate_dataset", lambda *_: (dataset, data))
    monkeypatch.setattr(train_eval, "training_policy", lambda state, _: state)
    monkeypatch.setattr(cli, "read_sample", lambda *a, **kw: ({}, np.zeros(14), np.zeros((16, 14))))
    pred = np.zeros((16, 14))
    policy = SimpleNamespace(infer=lambda obs, noise: {"actions": pred})
    evaluator = train_eval.TrainEvaluator(config)
    with pytest.raises(ValueError, match="Missing historical Best"):
        evaluator.initialize(require_best_at=1)
    evaluator.initialize()
    assert list(evaluator.plan[0]) == [0, 16]
    for step, error, expected in [(1, 1, 1), (2, 1, 1), (3, 2, 1), (4, 0, 4)]:
        source = run / str(step)
        (source / "params").mkdir(parents=True)
        (source / "assets").mkdir()
        (source / "params/model").write_text(str(step))
        pred[:] = error
        pred[:, [6, 13]] = 0.5
        caplog.clear()
        row = evaluator.evaluate(policy, step)
        assert "window=" not in capsys.readouterr().out
        assert [m for m in caplog.messages if "Progress:" in m] == [
            f"[OpenLoop] Progress: {n}/30" for n in (10, 20, 30)
        ]
        assert "Eval Loss:" in caplog.text
        assert ("[Best] Updated" if step == expected else "[Best] No improvement") in caplog.text
        assert row["loss"] == pytest.approx(0.9 * error**2 + 0.025)
        shutil.rmtree(source)  # Simulate Orbax removing Latest.
        evaluator = train_eval.TrainEvaluator(config)
        evaluator.initialize(require_best_at=step)
        assert evaluator.completed(step)
        assert evaluator.record["step"] == expected
        assert (run / "best/params/model").read_text() == str(expected)
        assert len(list(evaluator.snapshots.iterdir())) == 1
    pred.fill(np.nan)
    with pytest.raises(ValueError, match="Invalid prediction"):
        evaluator.evaluate(policy, 5)
    assert evaluator.completed(4)
    history = run / "open_loop/eval_history.json"
    history.write_text(json.dumps(evaluator.history[:-1]))  # Promotion succeeded just before interruption.
    pending = train_eval.TrainEvaluator(config)
    pending.initialize(require_best_at=4)
    assert not pending.completed(4)
    assert pending.record["step"] == 4
    with pytest.raises(ValueError, match="does not match"):
        train_eval.TrainEvaluator(config).initialize(require_best_at=5)
    history.write_text("[]")
    with pytest.raises(ValueError, match="Incomplete historical Best"):
        train_eval.TrainEvaluator(config).initialize(require_best_at=4)
    config.eval_stride = 8
    with pytest.raises(ValueError, match="configuration changed"):
        train_eval.TrainEvaluator(config).initialize()
    bounds["from"].pop()
    with pytest.raises(ValueError, match="Expected 30"):
        train_eval.TrainEvaluator(config)
