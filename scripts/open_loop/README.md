# HEX π0.5 开环评估

正式评估逻辑集中在 `eval_checkpoints.py`，不依赖测试文件。建议先用 `smoke_test` 检查推理链路，再用 `eval_checkpoints` 正式评估。两者都直接加载 checkpoint，不启动服务。以下命令在同一 Bash 终端运行。

## 1. AutoDL 环境

复用原训练环境时，确保实际导入的是新仓库源码。使用 `--eval-root` 时直接读取指定的本地测试集，无需改训练配置或移动数据。

```bash
cd /root/autodl-tmp/openpi-hex
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
PY=/root/autodl-tmp/openpi/.venv/bin/python
"$PY" -c 'import openpi; print(openpi.__file__)'
"$PY" -m scripts.open_loop.smoke_test --help
"$PY" -m scripts.open_loop.eval_checkpoints --help
ls /root/autodl-tmp/openpi/checkpoints/pi05_hex_fold_towel/
```

应导入 `/root/autodl-tmp/openpi-hex/src/openpi/__init__.py`。将以下示例中的 run、step、数据集、episode 编号改为实际值。`CKPT` 指向含 `params/` 或 `model.safetensors` 以及 `assets/` 的目录，不是 `params/` 本身。

```bash
RUN=/root/autodl-tmp/openpi/checkpoints/pi05_hex_fold_towel/exp01
CKPT="$RUN/10000"
EVAL_ROOT=/root/autodl-tmp/datasets/fold_towel_test
EP=0
EPS=0,1,2
COMMON=(--config-name pi05_hex_fold_towel --eval-root "$EVAL_ROOT" --num-steps 10 --seed 42)
ls "$RUN"
```

`EVAL_ROOT` 指向直接包含 `meta/info.json` 和 `data/` 的 LeRobot 数据集根目录，不是 `data/` 本身。更换路径后重新执行 `COMMON=(...)`。冒烟测试和正式评估共用该路径，归一化统计仍来自训练 checkpoint。

- 指定 `--eval-root` 时，默认以目录名作为 repo ID，也可同时传 `--eval-repo-id` 指定 ID。路径缺少上述文件或目录时直接报错。
- 不传 `--eval-root` 时，可用 `--eval-repo-id fold_towel_test` 按 LeRobot 默认位置加载。两者都不传则读取训练配置的数据集；选模建议使用未参与训练的轨迹。
- 本地路径会解析为绝对路径，写入 `smoke_report.json` 和 `eval_config.json`，并参与正式结果目录的哈希计算。不同路径不会共用续评缓存。

## 2. 冒烟测试

```bash
# 默认首帧、中间帧、最后一个完整窗口；首帧额外重复推理一次
"$PY" -m scripts.open_loop.smoke_test "${COMMON[@]}" --checkpoint-dir "$CKPT" --episode-id "$EP"

# 可选：指定起始帧，必须在 0..L-H 范围内
"$PY" -m scripts.open_loop.smoke_test "${COMMON[@]}" --checkpoint-dir "$CKPT" --episode-id "$EP" --frames 0,10,20
```

确认 `SMOKE TEST PASSED` 后再跑全量。报告和预测保存在 `$RUN/eval_checkpoints/smoke_test/step_<step>/<时间戳>/` 下的 `smoke_report.json`、`smoke_predictions.npz`。仅检查链路，不代表任务成功率。

## 3. 正式评估

按需选择一条命令。`--checkpoint-dir` 和 `--run-dir` 二选一，`--steps` 只搭配后者。`--eval-episode-ids` 必填，逗号分隔，不加空格。

```bash
# 单 checkpoint，单轨迹，所有完整窗口
"$PY" -m scripts.open_loop.eval_checkpoints "${COMMON[@]}" \
    --checkpoint-dir "$CKPT" --eval-episode-ids "$EP" --stride 1

# 单 checkpoint，多轨迹
"$PY" -m scripts.open_loop.eval_checkpoints "${COMMON[@]}" \
    --checkpoint-dir "$CKPT" --eval-episode-ids "$EPS" --stride 1 --resume

# 小规模集成验证：指定两个实际存在的 step，每隔 8 帧推理
"$PY" -m scripts.open_loop.eval_checkpoints "${COMMON[@]}" \
    --run-dir "$RUN" --steps 5000,10000 --eval-episode-ids 0,1 --stride 8 --resume

# 整个 run 按数字 step 顺序评估，固定同一组轨迹
"$PY" -m scripts.open_loop.eval_checkpoints "${COMMON[@]}" \
    --run-dir "$RUN" --eval-episode-ids "$EPS" --stride 1 --resume
```

- `--num-steps 10` 是采样迭代次数；预测长度 H 从模型配置读取，当前为 16。`--stride` 是相邻观测起始帧的间隔。逐帧读取图像，不缓存整条视频。只比较 `action[t:t+H]` 完整窗口，L=300、H=16、stride=1 时共 285 个。
- 正式评估每完成一条轨迹就写入 NPZ。中断后原命令加 `--resume` 重跑，复用通过形状与可读性检查的完整轨迹，未完成的轨迹从头算。不加 `--resume` 会重算并覆盖该配置结果。
- 终端 `Evaluation output:` 给出结果目录。配置、Git commit、设备或所选 checkpoint 列表变化会产生不同目录。没有对模型权重、数据集内容或未提交源码做哈希；原地替换这些内容后不要用 `--resume`。不要并行运行完全相同的配置。

## 4. 正式结果

目录：`$RUN/eval_checkpoints/<配置摘要>/`。

| 文件 | 内容 |
|---|---|
| `eval_config.json` | 配置、步数、数据集、固定轨迹和有效帧号 |
| `eval_checkpoints.csv` | 每个 step 一行，按动作组列出 mean、peak、peak_max、前 K 步 MSE |
| `eval_checkpoints.json` | 按 step 保存汇总，包括各 horizon 和逐关节误差 |
| `step_<step>/metrics.json` | 各轨迹指标及等权汇总 |
| `step_<step>/episode_<id>.npz` | `frame_indices`、`state`、`pred_actions`、`gt_actions`；动作形状 `(N,H,14)` |

动作顺序为 `[左臂6, 左爪, 右臂6, 右爪]`，比较绝对关节动作与夹爪 trigger。优先分开看 `arm` 和 `gripper`。每条轨迹先对每窗口的 H 步及组内维度取平方误差均值，再取窗口均值、峰值。跨轨迹等权平均得到 `mean`、`peak`；各轨迹峰值的最大值为 `peak_max`。`horizon_mse[9]` 是第 10 个动作的误差，`prefix_mse['10']` 是前 10 个动作的平均误差。

```bash
OUT=/替换为终端打印的评估目录
"$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
for step, metrics in json.loads((Path(sys.argv[1]) / 'eval_checkpoints.json').read_text()).items():
    print(step, 'arm:', metrics['arm']['mean'], 'gripper:', metrics['gripper']['mean'])
PY
```

## 5. JAX 训练时自动选模（HEX 叠毛巾默认开启）

`pi05_hex_fold_towel` 默认每 1000 步保存一次，验证集路径为 `/home/blank/huangjiajie/hex-30-lerobot`。如需改用第 1 节的路径，请在训练命令后加 `--eval-root "$EVAL_ROOT"`。

```bash
"$PY" scripts/train.py pi05_hex_fold_towel --exp-name exp_eval
```

仅支持单进程 HEX π0.5。验证集必须与训练集分开且恰好有 30 条轨迹。默认每 16 帧取一个完整的 16 步窗口，丢弃不足 16 帧的尾部，固定 seed=42、采样 10 步。每次保存后同步评估，按轨迹等权汇总，原始动作空间 `0.9 × arm.mean + 0.1 × gripper.mean` 严格降低才更新 Best。用于选模的数据不宜再用作独立测试集。

开启后忽略 `keep_period`，Orbax 只保留最新数字目录供续训，`best/` 为指向 `open_loop/.snapshots/` 中推理权重的相对符号链接（导出用 `cp -aL "$RUN/best" /目标路径`）。`open_loop/` 下保存配置、每条轨迹指标、JSON/CSV 历史，不保存预测 NPZ。评估失败会停止训练并保留原 Best；用原命令加 `--resume` 会先补评未完成的 Latest。请使用新实验目录，避免已有周期备份被自动清理。使用 `--no-open-loop-eval` 可关闭评估并恢复原保存策略。

### 从已完成的 30k HEX 实验续训到 300k（仅 JAX）

先停训并完整备份原实验目录（包括 `best` 相对链接、隐藏的 `.snapshots`、评估历史、Latest 和 SwanLab ID）。下一次保存会清理旧 Latest。沿用原实验名及原训练命令的路径、数据、归一化、优化器和评估参数，不要用 `--overwrite`。例如：

```bash
"$PY" scripts/train.py pi05_hex_fold_towel --exp-name exp_eval --resume --extend-to-300k
```

只在显式启用该选项时扩展总步数，普通训练和普通 `--resume` 不变。每次中断后重复同一命令。按恢复的 AdamW 计数，在 30k 从原余弦调度的末值（默认 2.5e-6）线性升到 35k 的 1e-5，再余弦降至 300k 的 5e-7。若初训覆盖了 LR 参数，必须传入相同参数；checkpoint 不保存调度配置。保持 EMA 关闭。核对启动日志中恢复的更新数（`29999/` 通常对应 30000 次更新）、LR 和历史 Best。若缺少 Latest、历史 Best 或评估历史，程序会停止，不会从头训练。未完成评估的 Latest 会先补评，新结果严格优于历史最低 loss 才更新 Best。

## 6. 本地 CPU 测试

```bash
python3 -m pytest -q scripts/open_loop/test_cpu.py
```

所有 CPU 测试集中在 `test_cpu.py`，删除该文件不影响正式评估或 GPU 冒烟测试。默认用 NumPy 和 pytest 验证模拟推理、结果文件和断点续评。模拟评估覆盖 4 个 checkpoint、3 条轨迹，每个 checkpoint 555 个窗口。查看理论和实测 MSE：

```bash
python3 -m pytest -q -s scripts/open_loop/test_cpu.py -k full_mock_evaluation
```

可选：在已安装 OpenPI、LeRobot 和视频解码依赖的环境中，指定本地 HEX 数据集。默认使用第 0 条轨迹，所选轨迹至少需要 H+1 帧。未设置 `OPEN_LOOP_EVAL_ROOT` 时跳过该测试。

```bash
OPEN_LOOP_EVAL_ROOT=/实际数据集路径 OPEN_LOOP_EPISODE=0 \
    python3 -m pytest -q -rs scripts/open_loop/test_cpu.py -k real_dataset
```

真实数据测试使用 `pi05_hex_fold_towel` 配置，抽查前两个、中间和最后一个完整窗口，用原始逐帧记录核对动作和状态，再用全零策略验证误差。它不加载模型权重，不能代替 GPU 冒烟测试。
