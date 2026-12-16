"""Native HEX transport: keep only the latest undecoded sample of each input."""

from collections import deque

import zenoh


def _take(queue):
    # A single pop avoids losing a concurrent arrival between reading and clearing.
    try:
        return queue.pop()
    except IndexError:
        return None


class PolicyNode:
    """Single-consumer policy endpoint. Start/close from the consumer thread."""

    def __init__(
        self,
        config,
        *,
        key_prefix="",
        express=False,
        obs_topic="policy/dual/observation",
        inference_topic="policy/dual/inference",
        joint_topic="policy/dual/action",
    ):
        prefix = key_prefix.strip("/")
        topics = (obs_topic, inference_topic, joint_topic)
        keys = [f"{prefix}/{topic}" if prefix else topic for topic in topics]
        if len(set(keys)) != 3 or any(not t or "*" in t for t in keys):
            raise ValueError("Expected three distinct, concrete policy topics")
        self._obs_key, self._inference_key, self._joint_key = keys
        if type(express) is not bool:
            raise ValueError("express must be boolean")
        self._express = express
        self._config = config
        self.session = None
        self._publisher = None
        self._subscribers = []
        self._observations = deque(maxlen=1)
        self._inference = deque(maxlen=1)

    def start(self):
        if self.session is not None:
            return
        self.session = zenoh.open(self._config)
        try:
            for key, queue in ((self._obs_key, self._observations), (self._inference_key, self._inference)):
                sub = self.session.declare_subscriber(key, lambda sample, q=queue: q.append(sample.payload.to_bytes()))
                self._subscribers.append(sub)
            self._publisher = self.session.declare_publisher(
                self._joint_key, congestion_control=zenoh.CongestionControl.BLOCK, express=self._express
            )
        except BaseException:
            self.close()
            raise

    def take_observation(self):
        return _take(self._observations)

    def take_inference(self):
        return _take(self._inference)

    def publish_action(self, payload):
        if self._publisher is None:
            raise RuntimeError("PolicyNode is not started")
        if not isinstance(payload, bytes):
            raise TypeError("Expected encoded action bytes")
        self._publisher.put(payload)

    def close(self):
        self._publisher = None
        self._subscribers.clear()
        if self.session is not None:
            self.session.close()
            self.session = None
        self._observations = deque(maxlen=1)
        self._inference = deque(maxlen=1)
