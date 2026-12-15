
import numpy as np

from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

# 1. 选择模型
config = _config.get_config("pi05_droid")

# 2. 下载 checkpoint
checkpoint_dir = download.maybe_download(
    "gs://openpi-assets/checkpoints/pi05_droid"
)

print("Checkpoint:", checkpoint_dir)

# 3. 加载模型
print("Loading model...")

policy = policy_config.create_trained_policy(
    config,
    checkpoint_dir
)

print("Model loaded!")

# 4. 查看模型需要的输入字段
print("Input fields:")
print(policy.metadata)

