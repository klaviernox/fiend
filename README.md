# FIEND: Fast Inference Engine for Ningbo Doudizhu

**FIEND**（**F**ast **I**nference **E**ngine for **N**ingbo **D**oudizhu）是一套面向 **4 人两副牌宁波斗地主**（含大小王全百搭、蝴蝶双飞重叠、12 张超长炸弹与单轮叫分）的高性能 C++20 博弈引擎与四席位非对称 CTDE PPO 强化学习 AI 系统。

---

## 核心特性

- **极速零剪枝 C++20 引擎**：完整保留“留自然牌、强行用王顶替（$e > 0$）”与跨逻辑牌型多义性，严格执行同 `(c_phys, M_logic)` 比较等价类去重；Ryzen 7 7700（16 线程）实测吞吐达 **2,616 万 steps/s（23.8 万 games/s）**。
- **20 字节紧凑 Ragged 流水线 + GPU 端实时展开**：针对多王自由出牌高达 **55,227** 的长尾候选动作，C++ `VecEnv` 仅零拷贝导出 20 字节原始 `Action` 结构与线性扫描逻辑分组索引，由 PyTorch GPU 端以 `BF16` 实时展开 Thermometer 与 **Post-State 扣牌余牌**特征，传输与 Buffer 内存压缩 **50×**。
- **唯一合法动作内核自动快进**：自动在 C++ 内部快进强制 `PASS`、末手单牌与双王强制叫 `3` 分等 $|\mathcal{A}| == 1$ 回合（同时完整写入历史序列保留记牌信息），实测省去 **38%～47%** 无效神经网络推理。
- **四席位非对称 CTDE PPO 与无损探索机制**：
  - `Landlord / Down / Across / Up` 四席位独立 `Split-Encoder` 策略网络（各 `2.56M` 参数）+ 共享阵营胜率 BCE `OracleCritic`（`2.34M` 参数，彻底消除地主/农民 9 倍 MSE 梯度失衡）；
  - **退火式组内变体数对数先验（Log-Multiplicity Prior）** + **归一化逻辑牌型边际熵（Normalized Logical Marginal Entropy）** + **动作预算动态分桶（Action-Budgeted Minibatching）**；
  - 80% 最新自博弈 + 20% 历史快照对手池（`HistoricalOpponentPool`）。
- **二期单轮叫分与联合微调**：复用一期 BCE `OracleCritic` 做蒙特卡洛期望收益差预热与 **Rao-Blackwell 叫分方差缩减**，配合跨 Rollout 持久化无偏缓冲与两段式联合微调。
- **推理期显式对手手牌推断 + Belief-Guided 搜索 + C++ 残局精确求解**：
  - **`BeliefNet`（`2.40M` 参数）**：严格基于不完美信息观测预测三家对手各点数归属分布、边际期望张数与炸弹威胁；
  - **C++20 零拒绝加权确定化 + 持久化线程池 `RolloutBatch`**：单遍 $O(N_{\text{unseen}})$ 采样严格保证 108 张牌守恒、三家精确手牌数与**地主未出公开底牌确定性硬约束**，并在 GPU 端批量展开 $M = K \times W$ 个平行世界做 $D$ 步策略前瞻与 `OracleCritic` 叶子估值；
  - **C++ 残局 Alpha-Beta 精确求解器**：65,536 槽时间戳置换表 + 一步直胜剪枝，当四家总剩牌 $\le 28$ 时无缝切入精确胜负求解。
- **交互式 CLI 与 AI 透视工具**：支持人类任选座位人机对战、纯 AI 观战复盘、JSON 残局导入、**推理期搜索开关**，以及实时 **Top-5 动作概率/搜索胜率 EV**、**`BeliefNet` 对手手牌与炸弹预警**和 **`OracleCritic` 地主胜率折线图**。

---

## 系统架构

```mermaid
flowchart LR
    A["C++20 VecEnv (Thread Pool, Forced-Move Auto-Advance)"] -->|"state 802d + oracle 1126d + bid 136d + 22B hist + 20B raw_actions"| B["GPU BF16 Feature Unpacker"]
    B --> C["4x SeatActor (Split-Encoder + Log-Multiplicity Prior)"]
    B --> D["OracleCritic (Team Win Prob BCE)"]
    B --> E["BiddingNet (Masked 0/1/2/3 Policy + Return Value)"]
    C -->|"Gumbel-Max Ragged Sample"| A
    E -->|"Bid Action"| A
    C --> F["20B Compact Ragged Buffer (Prob-Space GAE)"]
    D --> F
    F -->|"Action-Budgeted Minibatch"| G["CTDE PPO Update (Normalized Logical Entropy)"]
    G --> H["HistoricalOpponentPool & Duplicate Evaluators"]
    B --> I["BeliefNet (Opponent Hand & Bomb Posterior)"]
    I -->|"Zero-Rejection Determinizer + Bottom-Card Hard Constraint"| J["C++ RolloutBatch (Static ThreadPool) & Endgame Alpha-Beta"]
    C -->|"Top-K Candidates & D-Ply Lookahead"| J
    D -->|"Leaf Team Win Prob"| J
```

---

## 实测基准与验收结果

> 测试硬件：AMD Ryzen 7 7700 (8C16T) + NVIDIA GeForce RTX 5070 Ti (16 GB, BF16)

### 1. C++20 引擎吞吐与校验
- 通过 [docs/rules.md](docs/rules.md) 全部 **8 组边界回归测试** + **200 组含赖子手牌穷举完备性交叉校验**（6,987 个动作零漏报/零多报）+ **100 万局（1.096 亿步）** 多线程 Fuzz 压测（零崩溃、108 张牌严格守恒）。
- 单线程：**279 万 steps/s**；16 线程：**2,616 万 steps/s（23.8 万 games/s）**。

### 2. 一期纯出牌强化学习（`play_v1`，2,666 万有效步 / 1h45m，全新未见种子复式评测）

| 对阵（同牌换位复式） | 副数（局数） | 复式战绩 (W-D-L) | 净胜率 | 执地主胜率 | 执农民胜率 | Elo（95% CI） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `HeuristicBot` vs `RandomBot`（锚点） | 2,000 (4,000) | 1978 - 22 - 0 | 99.45% | 99.30% | 99.60% | 1000.0 → **1902.9** |
| **`Fiend_PlayV1` vs `HeuristicBot`** | **2,000 (4,000)** | **1571 - 423 - 6** | **89.12%** | **94.10%** | **84.15%** | **2268.3** (`+365.4 ± 24.5`) |
| **`Fiend_PlayV1` vs `RandomBot`** | **500 (1,000)** | **500 - 0 - 0** | **100.00%** | **100.00%** | **100.00%** | 1,000 局全胜 |

### 3. 二期单轮叫分 + 联合微调（`bid_joint_v2`，12.5m，全新未见种子 4 座位轮转复式）

| 对阵（4 座位轮转同牌复式） | 副数（局数） | 复式战绩 (W-D-L) | 净胜率 | 局均净得分 | 叫分分布 (0/1/2/3) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`JointV2(Bid+Play)` vs `Heuristic(Bid+Play)`** | 300 (1,200) | **221 - 67 - 12** | **84.83%** | **`+2.027 ± 0.195`** | 64.7% / 7.2% / 13.0% / 15.1% |
| **`JointV2(Bid+Play)` vs `HeuristicBid + Phase1Play`** | 1,000 (4,000) | **260 - 523 - 217** | **52.15%** | **`+0.063`** | 64.5% / 5.1% / 13.0% / 17.4% |
| 纯叫分消融：`JointV2Bid + Phase1Play` vs `HeuristicBid + Phase1Play` | 1,000 (4,000) | **164 - 689 - 147** | **50.85%** | **`+0.045`** | 地主占比 24.5% |

### 4. 显式对手手牌推断（`BeliefNet`）与推理期搜索增强

- **`BeliefNet` 在线自博弈监督训练**（`belief_v1`，200 万局内样本，耗时 176.9s，16,384 条未见验证集）：
  - 归属交叉熵 NLL：`1.0620`（均匀基线）→ **`0.8888`**（信息增益 **`+0.1732 nats/张`**）；
  - 对手单牌点数期望张数 MAE：`0.869` → **`0.598`**（误差下降 **31.2%**）；炸弹预警精度 **68%**（F1 = `0.335`）。
- **推理期搜索 vs 同权重纯策略直推 `FIEND-Greedy`**（均使用 `bid_joint_v2/best_joint.pt` 相同策略权重，严格不完美信息）：

| 对阵 / 消融配置 | 模式与规模 | 复式战绩 (W-D-L) | 净胜率 | Elo / 场均净分 | 单次搜索耗时 / 全步耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Belief + D=0 + EG(26)`（零前瞻消融） | random, 200 副 (400 局) | 20 - 163 - 17 | 50.75% | +5.2 Elo | 5.88 ms / 1.99 ms |
| `Uniform + D=4 + EG(26)`（无 BeliefNet 消融） | random, 200 副 (400 局) | 20 - 164 - 16 | 51.00% | +6.9 Elo | 56.60 ms / 19.11 ms |
| **`Belief + K=6, W=24, D=4 + EG(26)`** | random, 200 副 (400 局) | **33 - 153 - 14** | **54.75%** | **+33.1 Elo** | **53.94 ms / 18.30 ms** |
| **`Belief + K=8, W=64, D=8 + EG(28)`（默认）** | random, 200 副 (400 局) | **31 - 155 - 14** | **54.25%** | **+29.6 Elo** | **101.14 ms / 34.72 ms** |
| **`Belief + K=6, W=24, D=4 + EG(26)`（完整含叫分）** | standard, 150 副 (600 局) | **27 - 106 - 17** | **53.33%** | **`+0.160 分/局`** | **58.25 ms / 20.05 ms** |

> 消融结果显示 `BeliefNet` 与 `D >= 4`（至少满一轮四人响应）存在显著超加性协同；同时得益于 C++ 静态线程池与 GPU 批量吞吐的亚线性扩展，将推演规模放大 **7.1×**（`K=6,W=24,D=4` → `K=8,W=64,D=8`）单次搜索耗时仅增加 **1.87×**（~101 ms）。

---

## 目录结构

```text
fiend/
├── CMakeLists.txt              # C++20 核心库、测试程序与 nanobind 扩展构建入口
├── pyproject.toml              # Python 包元数据与 pytest 配置
├── docs/
│   ├── rules.md                # 宁波斗地主形式化规则与 8 组边界用例规范
│   ├── architecture.md         # 引擎编码、Split-Encoder、BCE Critic 与联合训练设计文档
│   └── action_space_analysis.md # 百万局全量动作空间摸底与 55,227 峰值消融报告
├── examples/
│   └── endgame_puzzle.json     # 残局导入示例文件
├── cpp/
│   ├── include/fiend/          # types.hpp, move_gen.hpp, game_state.hpp, encoder.hpp, vec_env.hpp, search.hpp
│   ├── src/                    # C++20 实现源码（含零拒绝确定化、静态线程池 RolloutBatch 与残局 Alpha-Beta）
│   ├── bindings/py_fiend.cpp   # nanobind 零拷贝 NumPy 扩展绑定
│   └── tests/test_engine.cpp   # 8 大边界用例、200 组穷举校验与百万局 Fuzz 压测
├── fiend/
│   ├── models/                 # actor.py, critic.py, bidder.py, belief.py, features.py, ragged.py
│   ├── rl/                     # buffer.py, ppo.py, bidding_ppo.py, league.py
│   ├── search/                 # belief_search.py (BeliefSearchEngine / BeliefSearchBot)
│   ├── bots/                   # heuristic_bot.py, policy_bot.py
│   ├── eval/                   # duplicate_eval.py, bidding_eval.py
│   └── cli/play.py             # 终端人机对战、观战复盘、推理搜索与 X-Ray 透视 CLI
├── scripts/
│   ├── train_play.py           # 一期纯出牌 CTDE PPO 训练脚本
│   ├── train_bid.py            # 二期叫分预热与联合微调脚本
│   ├── train_belief.py         # BeliefNet 在线自博弈监督训练脚本
│   └── bench_search.py         # 推理期搜索与消融基准评测脚本
└── tests/                      # Python 全套单元测试（33 项 pytest）
```

---

## 快速开始

### 1. 环境与编译

依赖：Python ≥ 3.10（推荐 Conda 环境）、PyTorch（CUDA）、`nanobind`、`numpy`、`tensorboard`、`pytest`，以及 C++20 编译器与 CMake + Ninja。

```powershell
# 安装 Python 依赖
pip install nanobind numpy tensorboard pytest

# Windows (MSYS2 UCRT64 g++ + Conda Python) 编译核心引擎与静态链接 .pyd 扩展
cmake -S . -B build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER="C:/msys64/ucrt64/bin/g++.exe" `
  -DPython_EXECUTABLE="<path-to-python.exe>"
cmake --build build
```

> Linux / macOS 下直接运行 `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build` 即可；编译完成后会自动将 `_fiend_cpp*.pyd/.so` 复制到 `fiend/` 目录。

### 2. 运行测试与压测

```powershell
# 运行 C++ 边界用例、穷举完备性校验与 100 万局多线程 Fuzz
.\build\test_engine.exe 1000000 16

# 运行全套 Python 单元测试（33 项，覆盖引擎、CUDA 20B 展开、PPO、M4/M5 及 Belief/搜索/残局求解）
pytest
```

### 3. 人机对战与 AI 思考透视

```powershell
# 1) 人类执 0 号位进行完整含叫分对局（启用 Belief-Guided 搜索 + 残局求解 + 全量透视）
python fiend/cli/play.py --ckpt checkpoints/bid_joint_v2/best_joint.pt --belief-ckpt checkpoints/belief_v1/best_belief.pt --search --mode standard --seat 0 --xray --device cuda

# 2) 纯 AI 4 席位观战复盘（纯策略直推模式）
python fiend/cli/play.py --ckpt checkpoints/play_v1/best_vs_heuristic.pt --watch --xray

# 3) 导入残局并开启搜索与透视分析（不传 --ckpt 时自动回退到内置 HeuristicBot）
python fiend/cli/play.py --ckpt checkpoints/bid_joint_v2/best_joint.pt --belief-ckpt checkpoints/belief_v1/best_belief.pt --search --puzzle examples/endgame_puzzle.json --seat 0 --xray --device cuda
```

### 4. 模型训练与监控

```powershell
# 一期：纯出牌 CTDE PPO 训练（bidding_mode=RANDOM，600 轮约 1.5~2 小时）
python scripts/train_play.py `
  --run-name play_v1 --num-envs 512 --num-threads 14 --steps-per-seat 8192 `
  --total-updates 600 --eval-interval 20 --eval-deals 200 --pool-add-interval 15

# 二期：基于一期最佳权重做叫分预热 + 两段式联合微调（200 轮约 12~15 分钟）
python scripts/train_bid.py `
  --run-name bid_joint_v2 --play-ckpt checkpoints/play_v1/best_vs_heuristic.pt `
  --num-envs 512 --num-threads 14 --freeze-play-updates 60 --total-updates 200

# 三期：训练显式对手手牌推断网络 BeliefNet（200 万样本约 3 分钟）
python scripts/train_belief.py `
  --run-name belief_v1 --play-ckpt checkpoints/bid_joint_v2/best_joint.pt `
  --mode standard --num-envs 512 --num-threads 14 --total-steps 2000000

# 推理期搜索 vs 同权重纯策略复式评测（默认 K=8, W=64, D=8, EG=28）
python scripts/bench_search.py `
  --play-ckpt checkpoints/bid_joint_v2/best_joint.pt `
  --belief-ckpt checkpoints/belief_v1/best_belief.pt --mode standard --num-deals 150

# 启动 TensorBoard 查看训练与评测曲线
tensorboard --logdir runs
```

---

## 延伸文档

- [docs/rules.md](docs/rules.md)：宁波斗地主形式化牌型、百搭合法性协议、叫分与零和奖励规范
- [docs/architecture.md](docs/architecture.md)：C++ 引擎编码布局、Ragged 算子、Split-Encoder 与 CTDE PPO 技术细节
- [docs/action_space_analysis.md](docs/action_space_analysis.md)：百万局全量合法动作空间摸底与 55,227 峰值消融分析
