# FIEND 系统架构与算法设计文档

本文档汇总 FIEND 的核心数据结构、特征编码协议、网络结构与两阶段强化学习训练机制。完整游戏规则请参见 [rules.md](rules.md)。

---

## 1. C++20 核心引擎与紧凑数据布局

### 1.1 20 字节紧凑 `Action` 与无碰撞物理牌编码
- 108 张两副牌压缩为 15 维 `uint8` 向量 `CardCount`（`3..2` 上限 8，`SJ/BJ` 上限 2）。
- 13 个自然点数（各占 4 bit，共 52 bit）+ 大小王（各占 2 bit，共 4 bit）可双射压入单个 `uint64_t`（56 bit），实现零碰撞哈希去重。
- 单个合法动作 `Action` 严格对齐为 **20 字节**：
  - `0..14`：`uint8 phys[15]`（实际消耗物理牌）
  - `15`：`uint8 total`（消耗总张数）
  - `16..19`：`Move { type, rank, length, pad }`，其中 `pad` 写入逻辑牌型级自愿顶替王数 $e = w(a.\text{phys}) - \min_{t \in \mathcal{T}(M_{\text{logic}})} d_{\min}(h, t) \in [0, 4]$。
- `move_gen.cpp` 对 `TRIPLE_PAIR` 采用解析去重（零哈希表），对 `BUTTERFLY` 采用带时间戳的开放寻址哈希表按 52 bit 自然牌键去重，且所有输出天然按 `M_logic` 连续分组，方便 `VecEnv` 以一次 $O(\sum M_i)$ 线性扫描导出 `logic_group_ids`、`action_group_counts`、`group_env_ids` 与 `num_logic_groups`。

### 1.2 `VecEnv` 并行步进与强制动作快进
- 持久化线程池并行推进 $B$ 个牌局，每个环境独享 `GameState`、`Rng` 与 `MoveGenScratch`（无锁竞争）。
- **强制步自动快进**：当 $|\mathcal{A}(s)| == 1$（跟牌打不过强制 `PASS`、自由出牌末手单牌、或叫分阶段双王强制叫 `3` 分）时直接在 C++ 内核自动执行并完整写入 `history` 与 `played_cards`，跳过约 **38%～47%** 的无效神经网络推理。
- **流局精确标记**：每步对比 `redeal_count` 导出 `redealed[B]`，确保四家不叫流局后即使新发手牌撞上先手双王自动快进也能 100% 精准清算旧局叫分样本。

---

## 2. 特征工程协议

所有牌张计数统一使用 **Thermometer（温度计）编码**（13 自然点数 $\times 8$ + 2 王 $\times 2 = 108$ 维）：

| 特征张量 | 维度 / 格式 | 生成端 | 组成说明 |
| :--- | :--- | :---: | :--- |
| `state_feats` | `float32[B, 802]` | C++ | 己方手牌 (108) + 公开底牌 (108) + 未知余牌 (108) + 相对视角四家已出牌 (432) + 四家余牌数/报单/报双/$\le 5$/地主标记 (20) + 相对地主站位 One-hot (4) + 桌面 `last_move` / `last_player` / `pass_count` / `highest_bid` / 自由出牌标志 (22) |
| `oracle_feats` | `float32[B, 1126]` | C++ | 完整 `state_feats` (802) + 其余三家真实私有手牌 (324) |
| `bid_feats` | `float32[B, 136]` | C++ | 25 张手牌 (108) + 叫分顺位 One-hot (4) + 当前最高分 One-hot (4) + 相对席位前序叫分状态 (16) + 王数/炸弹数/大牌数/末家全零标志 (4) |
| `history_raw` | `uint8[B, L, 22]` | C++ | 最近 $L=24$ 步右对齐紧凑记录：`[valid(1B), rel_player(1B), Action(20B)]`；GPU 端实时展开为 `128` 维序列输入 GRU |
| `raw_actions` → `action_feats` | `uint8[N, 20]` → `bf16[N, 236]` | C++ 传输 / GPU 展开 | 消耗物理牌 `phys` (108) + **扣牌后剩余手牌 `hand - phys` (108)** + 逻辑牌型 One-hot (10) + 10 维标量（总张数、用王数、自愿顶王数 $e$ 及标志、rank、length、硬炸/软炸/天王炸、$\ln C_s$） |

---

## 3. 四席位非对称 Actor-Critic（一期出牌）

### 3.1 `SeatActor`（Split-Encoder，每席位 `2.56M` 参数）
- 按相对地主位置拆分为 4 个独立策略网络与独立优化器（`Landlord / Down / Across / Up`）。
- **`StateBackbone`（每步 1 次）**：1 层 `GRU(128)` 聚合历史序列 + 3 层 Pre-LN `ResMLP(512)` 提取状态嵌入 $z_s \in \mathbb{R}^{256}$。
- **`ActionHead`（对变长 $N$ 个候选并行执行）**：GPU 实时展开 20B 动作特征 → 2 层 `MLP(256)` 得 $z_a$ → 特征调制融合 $\text{MLP}_{\text{score}}(z_s[e_i] \odot z_a,\ z_a) \to f_\theta(s, a)$。
- **退火式组内变体数对数先验**：
  $$\text{logit}_{\text{eff}}(s, a) = f_\theta(s, a) - \tau \ln C_s(a.\text{logic})$$
  初始 $\tau = 1.0$ 保证所有唯一逻辑牌型 $M_{\text{logic}}$（最多 269 个）获得严格均匀的 $1/K$ 初始探索概率；前 `2M` 决策步线性退火至 $\tau = 0.0$，保持渐近策略 100% 零偏置。
- **归一化逻辑牌型边际熵**：用 `scatter_add` 按 `logic_group_ids` 聚合逻辑牌型边际概率 $P(M_j \mid s)$ 并除以 $\ln K$，使熵严格落在 $[0, 1]$ 且对同逻辑牌型内物理变体拆分梯度恒为 0。

### 3.2 BCE `OracleCritic` 与概率空间 GAE($\lambda$)
- 共享 `OracleCritic`（`2.34M` 参数）直接预测当前行动方所属阵营的获胜概率 $\hat{p} = \sigma(\text{logit}_p) \in (0, 1)$，与零和期望回报成仿射映射：$\hat{V}_{\text{LL}} = (2\hat{p} - 1) \cdot 3M$，$\hat{V}_{\text{P}} = (2\hat{p} - 1) \cdot M$。
- 在概率空间直接计算 $\gamma = 1.0$、$\lambda = 0.95$ 的 GAE($\lambda$)；Rollout 截断处利用严格两阵营零和关系（同队取 $\hat{p}_{\text{next}}$，异队取 $1 - \hat{p}_{\text{next}}$）自举，自举目标 $p_t^{\text{target}} = \hat{p}_t + A_t^{(p)}$ 严格满足凸组合约束 $p_t^{\text{target}} \in [0, 1]$，直接以 `BCEWithLogitsLoss` 训练。

### 3.3 动作预算分桶与历史对手池
- PPO 经验池按 20 字节紧凑格式存储，Advantage 按单席位全局归一化，Minibatch 按 `max_actions_per_minibatch = 65,536` 动态装桶，杜绝极端多王局面触发显存尖峰。
- 自博弈采样采用 80% 最新四席位互博 + 20% 历史快照对手池（快照持久化保存各自校准时的 `prior_tau`）。

---

## 4. 二期单轮叫分与联合微调

1. **蒙特卡洛预热**：利用冻结一期 BCE `OracleCritic` 对每条 25 张私有手牌补全 $K=6$ 次未知 83 张牌，计算“拿底牌做地主 vs 做农民”的期望收益差，并加入二次风险厌恶项 $-\alpha b^2$（默认 $\alpha = 0.14$）生成平滑四档预热标签。
2. **Rao-Blackwell 方差缩减与持久化无偏缓冲**：`BidRolloutBuffer` 跨 Rollout 持久化保存进行中牌局的叫分记录（消除截断短局幸存者偏差），并在进入出牌第 1 手时记录 `OracleCritic` 零和期望得分 $\hat{R}_p^{\text{oracle}}$，以 `0.5 * R_terminal + 0.5 * R_oracle_turn1` 混合回报大幅降低叫分梯度方差。
3. **两段式大 Batch 训练**：每攒满 $\ge 2,048$ 条已结算非强制叫分样本更新一次 `BiddingNet`；前 60 轮冻结一期出牌权重专训叫分，后 140 轮以极低学习率（`actor_lr = 3e-5`）与叫分倍率权重 $M \in \{1, 2, 3\}$ 联合精调，并采用 **4 座位轮转同牌复式评测**（同策略对抗方差严格为 0）进行客观验收。
