# HEX 双臂叠毛巾：π₀.₅ 算法端

仿真端仍负责采集和执行。算法端使用 DP 的 Zenoh + `proto_util` 协议，直接调用 `pi05_hex_fold_towel`，不启动 WebSocket，也不需要 DP 权重。以下命令在 `openpi-hex` 根目录执行。

| 模式 | 真实模型 | Zenoh 会话 | 需要仿真端 |
| --- | --- | --- | --- |
| `check_protocol.py` | 否 | 无 | 否 |
| `run_pi05.py` | 是 | 无 | 否 |
| `run_pi05.py --serve` + 本地 YAML | 是 | 仅本机回环 | 是 |

## 1. 准备本地环境

协议检查需要 NumPy、OpenCV、PyYAML、支持 `hex_util_zenoh.proto_util` 的 HEX 包及 ACT/DP 共享源码。真实推理还需要在同一个 Python 环境装好 OpenPI 及其依赖；联调需要 `eclipse-zenoh`。不要把不同 Python 版本的 site-packages 混用。

```bash
python -c 'import cv2, yaml, zenoh, openpi; from hex_util_zenoh.proto_util import pack, unpack'
```

离线运行前需预先备好本地 checkpoint（含归一化统计）、分词器等模型资源。缺少缓存时 OpenPI 可能尝试下载；不打开 Zenoh 不等于禁止所有下载。下面直接使用已配置的 Python，不执行依赖同步。

## 2. 仅验证协议

```bash
PYTHONPATH=src ~/miniconda3/envs/maniskill/bin/python scripts/simulation_proto/check_protocol.py
```

使用原始 `pi05_joint.yaml` 的默认参数和模拟模型，检查 RGB、关节排列、夹爪、使能和时间戳。故意传入坏消息会产生一条 warning，最后应显示 `HEX protocol check passed`。这不验证真实模型或网络。

## 3. 真实模型离线自测

编辑 `scripts/simulation_proto/pi05_joint_local.yaml`：将 `checkpoint: null` 换成本地训练步数目录，核对 `baselines` 指向包含 `act` 和 `diffusion_policy` 的目录。也可用 `--checkpoint /绝对路径/训练步数` 覆盖 YAML。命令行相对路径从工作目录解析，YAML 的 checkpoint 相对路径从配置文件目录解析。

```bash
python scripts/simulation_proto/run_pi05.py --config scripts/simulation_proto/pi05_joint_local.yaml
```

合成一帧原生观测，调用模型并编码动作，不打开会话。默认成功日志为 `Offline: abs/pos, 15 steps`。合成观测只测试数据链路，不代表真实任务效果。

## 4. 同机联调（无需外网）

```bash
python scripts/simulation_proto/run_pi05.py --config scripts/simulation_proto/pi05_joint_local.yaml --serve
```

本地 YAML 与 DP 本地预设一致：算法端监听 `tcp/127.0.0.1:17447`，关闭多播和 gossip，忽略 `ZENOH_CONFIG`。先停止占用相同端口的 DP 服务。仿真端需处于相同网络命名空间并主动连接该端口。若已有仿真端是监听方，只在算法端 YAML 把 `listen/endpoints` 设为 `[]`，把 `connect/endpoints` 设为仿真端实际回环地址列表。双方都仅监听或都依赖自动发现时无法建立该连接。

`key_prefix` 必须匹配仿真端；默认本地前缀为 `dp_proto_local`，无前缀时改为 `""`。连接后需收到 `inference_enabled: true` 和新观测才会发送动作。Ctrl+C 停止。

| 方向 | 话题（不含前缀） | 内容 |
| --- | --- | --- |
| 订阅 | `policy/dual/observation` | 原生 header、三路相机、双臂反馈 |
| 订阅 | `policy/dual/inference` | 布尔推理开关 |
| 发布 | `policy/dual/action` | 原 header、abs/pos、默认 15 步、33 ms 间隔 |

**注意：省略 `--config` 会使用 `pi05_joint.yaml`。** 该配置在 `--serve` 下沿用 `ZENOH_CONFIG` 或开启局域网发现，不是回环隔离模式。两份 YAML 中的关节限幅及首步保护默认均关闭。

## 数据约定

- 输入：原始 qpos `[左6, 右6, 左夹爪, 右夹爪]`，三路 RGB 各自从 HWC 转 CHW，不做 DP 的 9 通道拼接。
- 输出：模型已还原绝对目标，算法端将 `[左6, 左夹爪, 右6, 右夹爪]` 重排回协议顺序，不再加 qpos。
- `steps` 决定每块发送多少步，不代表等待执行完再推理。启用时只消费最新观测，动作执行由仿真端负责。
- `shared` 按左右均值同步开合；`independent` 各自滤波；`continuous` 保留连续值并限制到 `[0,1]`。
