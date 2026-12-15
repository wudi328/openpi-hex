
import numpy as np
import time

from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.policies.droid_policy import make_droid_example
from openpi.shared import download


def main():

    # 1. 加载模型配置
    print("1. Loading config...")

    config = _config.get_config("pi05_droid")

    # 2. 获取 checkpoint
    print("2. Loading checkpoint...")

    checkpoint_dir = download.maybe_download(
        "gs://openpi-assets/checkpoints/pi05_droid"
    )

    # 3. 创建模型
    print("3. Creating policy...")

    policy = policy_config.create_trained_policy(
        config,
        checkpoint_dir
    )

    print("Model loaded successfully!")

    # 4. 构造随机观测
    print("4. Creating random observation...")

    obs = make_droid_example()

    # 5. 执行推理
    print("5. Running inference...")

    start = time.time()

    result = policy.infer(obs)

    elapsed = time.time() - start

    # 6. 获取动作
    actions = np.asarray(result["actions"])

    print("\n========== Inference Result ==========")

    print("Action shape:", actions.shape)
    print("Action dtype:", actions.dtype)
    print("Action min:", actions.min())
    print("Action max:", actions.max())
    print("Action has NaN:", np.isnan(actions).any())
    print("Inference time:", round(elapsed, 3), "seconds")

    print("\nFirst action:")
    print(actions[0])

    print("\nInference completed!")


if __name__ == "__main__":
    main()
