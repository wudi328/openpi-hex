import dataclasses
import os
import pathlib

import pytest

os.environ["JAX_PLATFORMS"] = "cpu"

from openpi.training import config as _config

from . import train


def test_extend_hex_only_on_explicit_resume(tmp_path):
    preset = _config.get_config("pi05_hex_fold_towel")
    config = dataclasses.replace(preset, exp_name="test", checkpoint_base_dir=str(tmp_path))
    assert train.prepare_config(config) is config
    resume = dataclasses.replace(config, resume=True)
    assert train.prepare_config(resume) is resume
    with pytest.raises(ValueError, match="--resume"):
        train.prepare_config(dataclasses.replace(config, extend_to_300k=True))
    requested = dataclasses.replace(resume, extend_to_300k=True)
    extended = train.prepare_config(requested)
    assert extended.num_train_steps == 300_000
    assert extended.ema_decay is None
    assert extended.lr_schedule.original_schedule is preset.lr_schedule
    assert extended.checkpoint_dir == config.checkpoint_dir
    assert preset.num_train_steps == 30_000
    with pytest.raises(FileNotFoundError, match="Missing HEX run"):
        train.main(requested)
    assert not config.checkpoint_dir.exists()


@pytest.mark.parametrize("config_name", ["debug"])
def test_train(tmp_path: pathlib.Path, config_name: str):
    config = dataclasses.replace(
        _config._CONFIGS_DICT[config_name],  # noqa: SLF001
        batch_size=2,
        checkpoint_base_dir=str(tmp_path / "checkpoint"),
        exp_name="test",
        overwrite=False,
        resume=False,
        num_train_steps=2,
        log_interval=1,
    )
    train.main(config)

    # test resuming
    config = dataclasses.replace(config, resume=True, num_train_steps=4)
    train.main(config)
