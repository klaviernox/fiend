# FIEND 编译、训练、评测与使用指南

本文档汇总 FIEND 的环境搭建、三阶段训练流水线、基准评测、交互式 CLI 以及推理期搜索参数调优方法。

---

## 1. 环境依赖与编译

### 依赖清单
- Python ≥ 3.10（推荐 Conda 环境）
- PyTorch（推荐 CUDA 12.x，支持 BF16）
- `nanobind`、`numpy`、`tensorboard`、`pytest`
- C++20 编译器（Windows 推荐 MSYS2 UCRT64 `g++`，Linux/macOS 使用 `g++` / `clang++`）+ CMake + Ninja

```powershell
pip install nanobind numpy tensorboard pytest
```

### 编译 C++20 核心引擎与扩展

**Windows (MSYS2 UCRT64 g++ + Conda Python)**：
```powershell
cmake -S . -B build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER="C:/msys64/ucrt64/bin/g++.exe" `
  -DPython_EXECUTABLE="<path-to-python.exe>"
cmake --build build
```

**Linux / macOS**：
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

> 编译完成后会自动将 `_fiend_cpp*.pyd/.so` 复制到 `fiend/` 目录；Windows 版本静态链接 `libstdc++` 与 `libwinpthread`，不依赖外部 MSYS2 DLL。

---

## 2. 校验与测试

```powershell
# 1) 运行 C++ 8 组规则边界用例、200 组穷举交叉校验与 100 万局多线程 Fuzz 压测
.\build\test_engine.exe 1000000 16

# 2) 运行全套 Python 单元测试（33 项，耗时约 12 秒）
pytest -v
```

---

## 3. 三阶段训练流水线

```powershell
# 一期：纯出牌四席位非对称 CTDE PPO 训练（bidding_mode=RANDOM，600 轮约 1.5~2 小时）
python scripts/train_play.py `
  --run-name play_v1 --num-envs 512 --num-threads 14 --steps-per-seat 8192 `
  --total-updates 600 --eval-interval 20 --eval-deals 200 --pool-add-interval 15

# 二期：基于一期权重做叫分预热 + 两段式联合微调（200 轮约 12~15 分钟）
python scripts/train_bid.py `
  --run-name bid_joint_v2 --play-ckpt checkpoints/play_v1/best_vs_heuristic.pt `
  --num-envs 512 --num-threads 14 --freeze-play-updates 60 --total-updates 200

# 三期：显式对手手牌推断网络 BeliefNet 在线自博弈监督训练（200 万样本约 3 分钟）
python scripts/train_belief.py `
  --run-name belief_v1 --play-ckpt checkpoints/bid_joint_v2/best_joint.pt `
  --mode standard --num-envs 512 --num-threads 14 --total-steps 2000000

# 启动 TensorBoard 实时查看曲线
tensorboard --logdir runs
```

---

## 4. 基准评测与消融脚本

```powershell
# 1) 完整含叫分 4 座位轮换复式评测（FIEND-Search vs 同权重 FIEND-Greedy）
python scripts/bench_search.py `
  --play-ckpt checkpoints/bid_joint_v2/best_joint.pt `
  --belief-ckpt checkpoints/belief_v1/best_belief.pt `
  --mode standard --num-deals 150

# 2) 无叫分 2-Game 复式评测与消融参数示例（如 --no-belief / --rollout-depth 0 / --no-endgame）
python scripts/bench_search.py `
  --mode random --num-deals 200 --top-k 8 --num-worlds 64 --rollout-depth 8 --endgame-threshold 28
```

---

## 5. 交互式 CLI 与 X-Ray 透视复盘

```powershell
# 1) 人类执 0 号位完整含叫分实战（开启 Belief-Guided 搜索 + 残局求解 + 全量透视）
python fiend/cli/play.py `
  --ckpt checkpoints/bid_joint_v2/best_joint.pt `
  --belief-ckpt checkpoints/belief_v1/best_belief.pt `
  --search --mode standard --seat 0 --xray --device cuda

# 2) 纯 AI 4 席位观战复盘（纯策略直推，可不占 GPU）
python fiend/cli/play.py --ckpt checkpoints/play_v1/best_vs_heuristic.pt --watch --xray --device cpu

# 3) 导入自定义残局 JSON 分析（不传 --ckpt 时自动回退至内置 HeuristicBot）
python fiend/cli/play.py `
  --ckpt checkpoints/bid_joint_v2/best_joint.pt `
  --belief-ckpt checkpoints/belief_v1/best_belief.pt `
  --search --puzzle examples/endgame_puzzle.json --seat 0 --xray --device cuda
```

交互模式内支持指令：`动作编号`、`p`（过牌）、`hint`（AI 支招）、`list [牌型词]`（筛选动作列表）、`xray`（热切换透视面板）、`q`（退出）。

---

## 6. 推理期搜索超参（`K` / `W` / `D` / `EG`）调优参考

- **`K` (`--search-top-k`)**：根节点评估的候选动作上限（受 `top_p=0.98` 截断）；当 Top-1 策略概率 $\ge 0.92$ 且未进入残局时自动跳过搜索。
- **`W` (`--search-worlds`)**：每个候选动作共享采样的平行世界数（公共随机数 CRN）。控制蒙特卡洛估计方差（$\text{SE} \propto 1/\sqrt{W}$）；在 GPU 上呈**显著亚线性**延迟扩展，性价比极高。
- **`D` (`--search-depth`)**：GPU 批量 `SeatActor` 前瞻有效决策步数（自动快进唯一动作）。控制叶子估值偏差；四人斗地主 1 轮响应约 4 步，耗时随 `D` **近似线性**增长。
- **`EG` (`endgame_card_threshold`)**：四家总余牌不高于该阈值时触发 C++ Alpha-Beta 精确胜负求解，未在节点预算内收束的世界无缝回退至神经网络前瞻。

| 使用场景 | 推荐 `(K, W, D, EG)` | 实测 / 预估单次搜索耗时（RTX 5070 Ti） | 说明 |
| :--- | :---: | :---: | :--- |
| **大样本快速批跑评测** | `(6, 24, 4, 26)` | ~50 ms | 速度与棋力平衡（已验证 +33.1 Elo / +0.160 分） |
| **日常 CLI / 默认强棋力** | **`(8, 64, 8, 28)`** | **~101 ms** | 2 轮完整战术前瞻 + 超低采样方差，无感延迟 |
| **实时外部对弈（1–3s 预算）** | `(8, 96, 8, 30)` | ~140–180 ms | 更低方差与更早残局精确解，仍远低于 1 秒上限 |
