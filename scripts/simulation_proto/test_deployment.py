"""Disposable CPU-only HEX integration check. Run directly, not through pytest.

python scripts/simulation_proto/test_deployment.py --duration 3
For separate hosts start --role server --host SERVER_PRIVATE_IP, then run
--role client --host SERVER_PRIVATE_IP with identical options. Use an isolated
simulation only. --hold on the server accepts external observations instead of
checking synthetic fixtures. No controller or physical hardware should subscribe.
"""

# Shared deployment modules are optional and resolved after parsing --config.
# ruff: noqa: PLC0415
import argparse
import multiprocessing as mp
from pathlib import Path
from queue import Empty
from queue import Queue
import sys
import time

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CAMERAS = ("base_camera", "left_hand_camera", "right_hand_camera")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def setup(args, *, server):
    sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
    from run_pi05 import add_deployment_paths
    from run_pi05 import network_config

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    add_deployment_paths(cfg["baselines"])
    cfg["zenoh"]["key_prefix"] = args.prefix
    cfg["policy"]["steps"] = args.steps
    endpoint = f"tcp/{args.host}:{args.port}"
    network = network_config(
        {
            "mode": "peer",
            "listen/endpoints": [endpoint] if server else [],
            "connect/endpoints": [] if server else [endpoint],
            "scouting/multicast/enabled": False,
            "scouting/gossip/enabled": False,
        }
    )
    return cfg, network


class MockPolicy:
    def __init__(self, args, marker):
        self.args = args
        self.marker = marker

    def infer(self, inputs):
        state = inputs["state"]
        require(state.shape == (14,) and np.isfinite(state).all(), "Invalid qpos")
        delay = self.args.delay_ms / 1000
        if not self.args.hold:
            for name, red in zip(CAMERAS, (50, 80, 110), strict=True):
                image = inputs["images"][name]
                require(image.shape == (3, 256, 256) and image.dtype == np.uint8, f"Bad camera {name}")
                np.testing.assert_allclose(image[:, 0, 0], [red, 30, 20], atol=2)
            np.testing.assert_allclose(state[1:], [*(np.arange(2, 13) / 100), 0.7002, 0.4185])
            # A special fixture gives the client a window to interrupt or queue a burst.
            if state[0] < 0:
                self.marker.put(b"started")
                delay = max(delay, 0.4)
        time.sleep(delay)
        block = np.tile(state[[0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13]], (16, 1))
        block[:, [6, 13]] = np.clip((state[12:] - 0.4185) / (0.7002 - 0.4185), 0, 1)
        if not self.args.hold:
            block[:, 0] += np.arange(16) * 0.001
        return {"actions": block}


def run_server(args, stop=None, ready=None):
    cfg, network = setup(args, server=True)
    from simulation_proto.transport.zenoh_node import PolicyNode

    from openpi.serving.zenoh_policy_server import HexPolicy
    from openpi.serving.zenoh_policy_server import ZenohPolicyServer

    node = PolicyNode(network, **cfg["zenoh"])
    node.start()
    try:
        # Reuse the production node's session for the test-only synchronization signal.
        marker = node._node.session.declare_publisher(f"{args.prefix}/test/started")  # noqa: SLF001
        model = MockPolicy(args, marker)
        if not args.hold:
            cfg["policy"]["gripper"]["mode"] = "independent"
        loop = ZenohPolicyServer(HexPolicy(model, **cfg["policy"]), **cfg["processing"])
        print(f"Mock server {args.host}:{args.port} prefix={args.prefix} (no checkpoint)", flush=True)
        if ready is not None:
            ready.set()
        while stop is None or not stop.is_set():
            if not loop.step(node):
                time.sleep(loop.poll)
    finally:
        node.close()


class MockSimulator:
    def __init__(self, args, session, topics):
        from hex_util_zenoh.proto_util import unpack
        from simulation.shared.action_contract import RobotContract
        from simulation_proto.benchmark import sample

        self.args = args
        self.timeout = 5 + args.delay_ms / 1000
        self.frame = unpack(sample(RobotContract()))
        self.frame["arm"]["left"]["grip_pos"] = [0.7002]
        self.frame["arm"]["right"]["grip_pos"] = [0.4185]
        self.pending = {}
        self.actions = Queue()
        self.started = Queue()
        prefix = args.prefix + "/"
        self.sub = session.declare_subscriber(
            prefix + topics["joint_topic"], lambda s: self.actions.put((time.monotonic(), s.payload.to_bytes()))
        )
        self.marker = session.declare_subscriber(prefix + "test/started", lambda _: self.started.put("started"))
        self.obs = session.declare_publisher(prefix + topics["obs_topic"])
        self.switch = session.declare_publisher(prefix + topics["inference_topic"])
        deadline = time.monotonic() + self.timeout
        while not (self.obs.matching_status.matching and self.switch.matching_status.matching):
            require(time.monotonic() < deadline, "Zenoh discovery timed out; check host, port and prefix")
            time.sleep(0.02)

    def enable(self, *, value):
        from hex_util_zenoh.proto_util import pack

        self.switch.put(pack({"inference_enabled": value}))
        time.sleep(0.05)

    def send(self, *, slow=False):
        from hex_util_zenoh.proto_util import pack

        stamp = time.time_ns()
        secs, nsecs = divmod(stamp, 10**9)
        self.frame["header"] = {"secs": secs, "nsecs": nsecs}
        first = -0.01 if slow else 0.01 + (stamp % 997) / 10000
        self.frame["arm"]["left"]["pos"][0] = first
        data = pack(self.frame)
        self.pending[stamp] = (time.monotonic(), first)
        self.obs.put(data)
        return stamp

    def receive(self, timeout):
        from hex_util_zenoh.proto_util import unpack

        try:
            end, payload = self.actions.get(timeout=timeout)
        except Empty:
            return None
        frame = unpack(payload)
        stamp = frame["header"]["secs"] * 10**9 + frame["header"]["nsecs"]
        require(stamp in self.pending, "Duplicate or unknown header")
        start, first = self.pending.pop(stamp)
        require(
            (frame["action_mode"], frame["arm_ctrl_mode"], frame["chunk_step_interval_ms"]) == ("abs", "pos", 33),
            "Bad action contract",
        )
        steps = self.args.steps
        left = np.tile(np.arange(1, 7) / 100, (steps, 1))
        left[:, 0] = first + np.arange(steps) / 1000
        np.testing.assert_allclose(frame["arm"]["left"], left, atol=1e-6)
        np.testing.assert_allclose(frame["arm"]["right"], np.tile(np.arange(7, 13) / 100, (steps, 1)))
        require(frame["grip"] == {"left": [[1.0]] * steps, "right": [[0.0]] * steps}, "Bad gripper order")
        return stamp, (end - start) * 1000

    def expect(self, stamp):
        result = self.receive(self.timeout)
        require(result is not None and result[0] == stamp, f"Missing or stale response for {stamp}")

    def interruptible(self):
        stamp = self.send(slow=True)
        try:
            self.started.get(timeout=self.timeout)
        except Empty as exc:
            raise TimeoutError("No inference-start marker") from exc
        return stamp

    def check(self):
        self.send()
        require(self.receive(0.15) is None, "Published while disabled")
        self.enable(value=True)
        self.expect(self.send())
        print("PASS Zenoh, RGB, state, actions, grippers, header and enable")
        self.interruptible()
        self.enable(value=False)
        require(self.receive(max(0.4, self.args.delay_ms / 1000) + 0.15) is None, "Published after stop")
        self.enable(value=True)
        self.obs.put(b"bad")
        time.sleep(0.1)
        self.expect(self.send())
        print("PASS stop during inference, re-enable and malformed-frame recovery")
        first = self.interruptible()
        burst = [self.send() for _ in range(5)]
        self.expect(first)
        self.expect(burst[-1])
        print("PASS latest-frame burst")
        self.pending.clear()
        self.stream()

    def stream(self):
        latencies = []
        start = time.monotonic()
        sent = 0
        last = None
        while time.monotonic() - start < self.args.duration:
            last = self.send()
            sent += 1
            time.sleep(max(0, start + sent / self.args.obs_hz - time.monotonic()))
            while (result := self.receive(0)) is not None:
                latencies.append(result[1])
        # Wait for the last observation, not one reply per frame (latest-only queue).
        deadline = time.monotonic() + 2 * self.timeout
        while last in self.pending and time.monotonic() < deadline:
            result = self.receive(self.timeout)
            if result is None:
                break
            latencies.append(result[1])
        require(bool(latencies) and last not in self.pending, "Missing final streaming reply")
        stats = np.percentile(latencies, [50, 95, 99])
        print(
            f"Sent={sent} received={len(latencies)} RTT ms: mean={np.mean(latencies):.2f} P50/P95/P99={stats.round(2)}"
        )


def run_client(args):
    cfg, network = setup(args, server=False)
    import zenoh

    with zenoh.open(network) as session:
        simulator = MockSimulator(args, session, cfg["zenoh"])
        try:
            simulator.check()
        finally:
            simulator.enable(value=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("auto", "server", "client"), default="auto")
    parser.add_argument("--host", default="127.0.0.1", help="Server bind address (server) or destination (client)")
    parser.add_argument("--port", type=int, default=17448)
    parser.add_argument("--prefix", default="pi05_mock_test")
    parser.add_argument(
        "--config",
        type=Path,
        default=HERE / "pi05_joint_local.yaml",
        help="Deployment settings except network and prefix",
    )
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--delay-ms", type=float, default=100)
    parser.add_argument("--duration", type=float, default=10)
    parser.add_argument("--obs-hz", type=float, default=30)
    parser.add_argument(
        "--hold", action="store_true", help="Standalone server only: echo simulated positions instead of test patterns"
    )
    args = parser.parse_args()
    if not (1 <= args.steps <= 16 and args.duration > 0 and args.obs_hz > 0 and args.delay_ms >= 0):
        parser.error("Invalid steps, duration, frequency or delay")
    if not args.prefix.strip("/") or (args.hold and args.role != "server"):
        parser.error("Use a dedicated prefix; --hold requires --role server")
    if args.role == "server":
        run_server(args)
    elif args.role == "client":
        run_client(args)
    else:
        if args.host != "127.0.0.1":
            parser.error("auto mode uses loopback only")
        ctx = mp.get_context("spawn")
        stop, ready = ctx.Event(), ctx.Event()
        process = ctx.Process(target=run_server, args=(args, stop, ready))
        process.start()
        try:
            require(ready.wait(10), "Server startup failed")
            run_client(args)
        finally:
            stop.set()
            process.join(3)
            if process.is_alive():
                process.terminate()
                process.join()
        require(process.exitcode == 0, "Server failed")
    print("PASS deployment test")


if __name__ == "__main__":
    main()
