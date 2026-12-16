"""Native HEX inference. Offline smoke test by default; --serve enables Zenoh."""

# Resolve optional ACT/DP imports only after reading the deployment paths.
# ruff: noqa: PLC0415
import argparse
import json
import logging
import os
from pathlib import Path
import sys

import yaml


def add_deployment_paths(root):
    root = Path(root).expanduser().resolve()
    act = root / "act/noeval"
    dp = root / "diffusion_policy/noeval/simulation"
    for path in (act, act / "simulation", dp):
        if not path.is_dir():
            raise FileNotFoundError(f"Check baselines in YAML: missing {path}")
    sys.path[:0] = [str(act / "simulation"), str(act), str(dp)]


def network_config(options):
    import zenoh

    if options is None:
        external = os.getenv("ZENOH_CONFIG")
        if external:
            return zenoh.Config.from_file(external)
        options = {"mode": "peer", "scouting/multicast/enabled": True, "scouting/gossip/enabled": True}
    network = zenoh.Config()
    for key, value in options.items():
        network.insert_json5(key, json.dumps(value))
    return network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("pi05_joint.yaml"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    checkpoint = args.checkpoint
    if checkpoint is None and cfg.get("checkpoint"):
        checkpoint = args.config.parent / Path(cfg["checkpoint"]).expanduser()
    if checkpoint is None or not checkpoint.expanduser().is_dir():
        parser.error("Specify an existing local checkpoint directory via --checkpoint or YAML checkpoint")
    add_deployment_paths(cfg["baselines"])

    from hex_util_zenoh.proto_util import unpack
    from simulation_proto.benchmark import sample

    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.zenoh_policy_server import HexPolicy
    from openpi.serving.zenoh_policy_server import ZenohPolicyServer
    from openpi.training.config import get_config

    model = create_trained_policy(get_config("pi05_hex_fold_towel"), checkpoint.expanduser().resolve())
    policy = HexPolicy(model, **cfg["policy"])
    loop = ZenohPolicyServer(policy, **cfg["processing"])
    if not args.serve:
        payload = loop.infer(sample(policy.contract))
        if payload is None:
            raise RuntimeError("Synthetic observation rejected; check motion limits")
        action = unpack(payload)
        logging.info(
            "Offline: %s/%s, %d steps", action["action_mode"], action["arm_ctrl_mode"], len(action["arm"]["left"])
        )
        return

    from simulation_proto.transport.zenoh_node import PolicyNode

    network = network_config(cfg.get("network"))
    logging.info("Starting native HEX node; waiting for inference_enabled")
    loop.run(PolicyNode(network, **cfg["zenoh"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
