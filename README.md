# FIEND: Fast Inference Engine for Ningbo Doudizhu

**FIEND**（**F**ast **I**nference **E**ngine for **N**ingbo **D**oudizhu）是一套面向 **4 人两副牌宁波斗地主**（含大小王全百搭、蝴蝶双飞重叠、12 张超长炸弹与单轮叫分）的高性能 C++20 博弈引擎、四席位非对称 CTDE PPO 强化学习框架与推理期搜索 AI 系统。

---

## 核心特性

- **极速零剪枝 C++20 引擎**：完整保留“留自然牌用王顶替（$e > 0$）”与跨逻辑牌型多义性，内置唯一合法动作内核快进（省去 38%–47% 无效推理），16 线程吞吐达 **2,616 万 steps/s（23.8 万 games/s）**。
- **20B 紧凑 Ragged 流水线 + GPU 端实时展开**：应对多王自由出牌最高 **55,227** 候选动作的长尾分布，C++ 仅导出 20 字节原始动作结构，由 PyTorch GPU 端 `BF16` 实时展开 Post-State 余牌特征，内存压缩 **50×**。
- **四席位非对称 CTDE PPO 与联合叫分**：`Landlord / Down / Across / Up` 独立 `Split-Encoder` 策略 + 共享阵营胜率 BCE `OracleCritic` + 退火对数先验与归一化逻辑边际熵；二期采用蒙特卡洛预热与 Rao-Blackwell 方差缩减联合微调单轮叫分网络。
- **推理期 `BeliefNet` + Belief-Guided 搜索 + C++ 残局求解**：严格不完美信息 `BeliefNet` 推断对手暗牌与炸弹威胁，结合公开底牌确定性硬约束、C++ 零拒绝确定化与静态线程池 `RolloutBatch` 做 GPU 批量前瞻，残局（$\le 28$ 张）无缝切换 Alpha-Beta 精确胜负求解。
- **交互式 CLI 与 X-Ray 透视**：支持人机对战、纯 AI 观战、残局 JSON 导入、推理期搜索切换，实时展示 Top-5 策略/搜索胜率 EV、对手炸弹预警与地主胜率折线。

---

## 核心基准摘要

> 测试平台：AMD Ryzen 7 7700 (8C16T) + NVIDIA RTX 5070 Ti (16 GB, BF16)，全部使用全新未见种子复式评测。完整消融表见 [docs/benchmarks.md](docs/benchmarks.md)。

| 模块 / 阶段 | 评测基准与规模 | 核心结果 |
| :--- | :--- | :--- |
| **C++20 核心引擎** | 100 万局（1.096 亿步）16 线程 Fuzz | **2,616 万 steps/s**，8/8 边界用例 + 200 组穷举零偏差 |
| **一期纯出牌 (`play_v1`)** | 2,000 副（4,000 局）vs `HeuristicBot` | **89.12%** 净胜率，**Elo 2268.3**（vs `RandomBot` 1,000 局全胜） |
| **二期叫分联合 (`bid_joint_v2`)** | 4 座位轮转复式 vs 全规则启发式 / 启发式叫分 | **84.83% (`+2.027 分/局`)** / **52.15% (`+0.063 分/局`)** |
| **推理搜索 (`BeliefNet` + Search + EG)** | 同权重 vs `FIEND-Greedy`（随机 200 副 / 叫分 150 副） | **`+33.1 Elo` (54.75%)** / **`+0.160 分/局`**，默认 `(8,64,8)` 仅 **101 ms/搜索步** |

---

## 快速开始

```powershell
# 1) 编译 C++20 引擎与 Python 扩展（Windows MSYS2 UCRT64 示例；Linux/macOS 见 docs/guide.md）
pip install nanobind numpy tensorboard pytest
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER="C:/msys64/ucrt64/bin/g++.exe" -DPython_EXECUTABLE="<path-to-python.exe>"
cmake --build build

# 2) 运行全套单元测试（33 项 pytest，约 12 秒）
pytest

# 3) 启动人机对战（开启 Belief-Guided 搜索 + 残局求解 + X-Ray 透视；无权重时自动回退内置启发式）
python fiend/cli/play.py `
  --ckpt checkpoints/bid_joint_v2/best_joint.pt `
  --belief-ckpt checkpoints/belief_v1/best_belief.pt `
  --search --mode standard --seat 0 --xray --device cuda
```

---

## 文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| [docs/guide.md](docs/guide.md) | 完整编译说明、三阶段训练命令、评测脚本、CLI 指南与 `K/W/D` 搜索调参 |
| [docs/benchmarks.md](docs/benchmarks.md) | 全部压测、复式 Elo、叫分消融、`BeliefNet` 指标与搜索深度/先验消融表 |
| [docs/architecture.md](docs/architecture.md) | 系统架构图、20B 紧凑编码、Split-Encoder、CTDE PPO、BeliefNet 与残局求解设计 |
| [docs/rules.md](docs/rules.md) | 宁波斗地主形式化牌型定义、百搭合法性协议、叫分与零和结算规范 |
| [docs/action_space_analysis.md](docs/action_space_analysis.md) | 百万局全量合法动作空间摸底与 55,227 峰值消融报告 |

---

## 项目结构

```text
fiend/
├── cpp/          # C++20 核心引擎、VecEnv、零拒绝确定化、静态线程池 RolloutBatch、残局求解器与 nanobind 绑定
├── fiend/        # Python 核心包：models/ (Actor/Critic/Bidder/Belief)、rl/、search/、bots/、eval/、cli/
├── scripts/      # 训练与评测入口：train_play.py, train_bid.py, train_belief.py, bench_search.py
├── tests/        # 33 项 Python 单元测试（引擎、CUDA 展开、PPO、叫分、BeliefNet 与搜索闭环）
├── docs/         # 规则、架构、指南、基准报告与动作空间分析文档
└── examples/     # 自定义残局 JSON 示例
```
