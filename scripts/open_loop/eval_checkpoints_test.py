"""Exercise the formal CLI without GPU dependencies."""

import csv
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.open_loop import eval_checkpoints as cli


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
    monkeypatch.setattr(cli.eval_dataset, "load_dataset", lambda config, repo, root: (dataset, data))
    loads = []
    calls = []

    def load(config, checkpoint, steps):
        loads.append(checkpoint.name)
        return SimpleNamespace(infer=lambda obs, noise: {"actions": np.full((4, 14), obs["value"])})

    def sample(dataset, data, config, episode, frame, *, verbose):
        calls.append((episode, frame))
        return {"value": episode}, np.zeros(14), np.zeros((4, 14))

    monkeypatch.setattr(cli.eval_policy, "load_policy", load)
    monkeypatch.setattr(cli.eval_dataset, "read_sample", sample)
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
    monkeypatch.setattr(cli.eval_dataset, "import_module", lambda name: module)
    _, data = cli.eval_dataset.load_dataset(config, repo_id, str(tmp_path))
    assert data.repo_id == (repo_id or tmp_path.name)
    assert calls == [(data.repo_id, tmp_path)] * 2


def test_invalid_selection(tmp_path):
    with pytest.raises(SystemExit):
        cli.parse_args(["--run-dir", str(tmp_path), "--eval-episode-ids", "1", "--eval-root", str(tmp_path)])
    args = cli.parse_args(["--run-dir", str(tmp_path), "--steps", "10", "--eval-episode-ids", "1"])
    with pytest.raises(ValueError, match="Missing"):
        cli.checkpoints(args)
    with pytest.raises(SystemExit):
        cli.parse_args(["--run-dir", str(tmp_path), "--eval-episode-ids", "1", "--stride", "0"])
