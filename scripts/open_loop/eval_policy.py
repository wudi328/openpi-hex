"""Checkpoint loading and paired sampling."""

from importlib import import_module

import numpy as np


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
