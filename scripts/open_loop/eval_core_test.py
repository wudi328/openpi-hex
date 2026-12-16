"""CPU-only checks for smoke-test components."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.open_loop import eval_dataset
from scripts.open_loop import eval_metrics
from scripts.open_loop import eval_policy
from scripts.open_loop import eval_results


def test_windows():
    assert eval_dataset.smoke_frames(300, 16) == [0, 142, 284]
    assert eval_dataset.smoke_frames(16, 16) == [0]
    with pytest.raises(ValueError, match="complete window"):
        eval_dataset.smoke_frames(15, 16)
    with pytest.raises(ValueError, match="Frame starts"):
        eval_dataset.smoke_frames(300, 16, [285])


def test_canonical_contract():
    raw = np.arange(14)[None, :]
    expected = np.array([[0, 1, 2, 3, 4, 5, 1, 6, 7, 8, 9, 10, 11, 1]])
    eval_dataset.checked_target(raw, expected, 1)
    with pytest.raises(AssertionError):
        eval_dataset.checked_target(raw, raw, 1)


def test_groups():
    gt = np.zeros((3, 16, 14))
    pred = gt.copy()
    assert eval_metrics.episode_metrics(pred, gt)["total"]["peak"] == 0
    pred[..., 6] = 1
    result = eval_metrics.episode_metrics(pred, gt)
    assert result["arm"]["mean"] == result["right_gripper"]["mean"] == 0
    assert result["left_gripper"]["mean"] == 1
    assert result["gripper"]["mean"] == 0.5
    assert result["total"]["mean"] == pytest.approx(1 / 14)


def test_horizon():
    gt = np.zeros((2, 16, 14))
    pred = gt.copy()
    pred[0, 5, :] = 2
    result = eval_metrics.episode_metrics(pred, gt)["total"]
    assert result["horizon_mse"][5] == 2
    assert result["prefix_mse"]["4"] == 0
    assert result["prefix_mse"]["8"] == 0.25
    assert result["peak"] == 0.25
    with pytest.raises(ValueError, match="matching"):
        eval_metrics.episode_metrics(pred, gt[:1])


def test_noise_and_policy():
    model = SimpleNamespace(action_horizon=16, action_dim=32)
    noise = eval_policy.make_noise(42, 6, 1, model)
    np.testing.assert_array_equal(noise, eval_policy.make_noise(42, 6, 1, model))
    assert not np.array_equal(noise, eval_policy.make_noise(42, 6, 2, model))
    policy = SimpleNamespace(infer=lambda obs, noise: {"actions": noise[:, :14]})
    assert eval_policy.predict(policy, {}, noise).shape == (16, 14)
    with pytest.raises(ValueError, match="label"):
        eval_policy.predict(policy, {"actions": noise}, noise)


def test_roundtrip(tmp_path):
    pred = np.ones((2, 16, 14), dtype=np.float32)
    eval_results.save_arrays(tmp_path / "pred.npz", pred=pred)
    eval_results.save_report(tmp_path / "metrics.json", eval_metrics.episode_metrics(pred, pred))
