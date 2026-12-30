# FIEND 系统架构与算法设计文档

本文档汇总 FIEND 的核心数据结构、特征编码协议、网络结构、两阶段强化学习训练机制以及推理期搜索架构。完整游戏规则请参见 [rules.md](rules.md)，评测数据参见 [benchmarks.md](benchmarks.md)。

```mermaid
flowchart LR
    A["C++20 VecEnv (Thread Pool, Forced-Move Auto-Advance)"] -->|"state 886d + oracle 1210d + bid 136d + 22B hist(L=64) + 20B raw_actions"| B["GPU BF16 Feature Unpacker"]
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
| `state_feats` | `float32[B, 886]` | C++ | **前缀 `[0..802)` 与 v1 位级完全兼容**（己方手牌 108 + 底牌 108 + 未知余牌 108 + 四家已出牌 432 + 余牌数/报单/地主标记 20 + 相对地主站位 4 + 桌面状态 22）+ **`[802..822)` 四家相对叫分历史 (20)** + **`[822..886)` 全盘 8 类牌型过牌负信息摘要 (64)**（仅记录对敌方阵营且余牌张数足够的过牌，对连对/飞机/蝴蝶按超长惩罚折算有效强度，零衰减） |
| `oracle_feats` | `float32[B, 1210]` | C++ | 完整 `state_feats` (886) + 其余三家真实私有手牌 (324)；v1 权重前向自动切片 `[0..802)` + `[-324:]` 兼容 |
| `bid_feats` | `float32[B, 136]` | C++ | 25 张手牌 (108) + 叫分顺位 One-hot (4) + 当前最高分 One-hot (4) + 相对席位前序叫分状态 (16) + 王数/炸弹数/大牌数/末家全零标志 (4) |
| `history_raw` | `uint8[B, L, 22]` | C++ | 最近 $L=64$ 步（v1 为 24）右对齐紧凑记录：`[valid(1B), rel_player(1B), Action(20B)]`；GPU 端实时展开为 `128` 维序列输入 `Pre-LN Transformer` 或 `GRU` |
| `raw_actions` → `action_feats` | `uint8[N, 20]` → `bf16[N, 236]` | C++ 传输 / GPU 展开 | 消耗物理牌 `phys` (108) + **扣牌后剩余手牌 `hand - phys` (108)** + 逻辑牌型 One-hot (10) + 10 维标量（总张数、用王数、自愿顶王数 $e$ 及标志、rank、length、硬炸/软炸/天王炸、$\ln C_s$） |

---

## 3. 四席位非对称 Actor-Critic（一期出牌）

### 3.1 `SeatActor`（Split-Encoder，v1 `2.56M` / v2 `6.26M` 参数）
- 按相对地主位置拆分为 4 个独立策略网络与独立优化器（`Landlord / Down / Across / Up`）。
- **`StateBackbone`（每步 1 次）**：`HistoryEncoder`（v1 为 1 层 `GRU(128, L=24)`；v2 升级为 **2 层 Pre-LN Transformer (`d=128, 4 heads, L=64`)**，利用右对齐相对步距位置编码 + `[CLS]` 池化 + PyTorch `SDPA`）+ Pre-LN `ResMLP`（v1 为 3 层 `512d`，v2 扩容为 **4 层 `768d`**）提取状态嵌入 $z_s \in \mathbb{R}^{256}$。
- **可选 KataGo 风格辅助信念头（`use_aux_belief`，训练期正则、推理期 0 ms 开销）**：在共享 `StateBackbone` 后挂载轻量线性头预测对手暗牌归属 `[B, 15, 3]`（牌张加权多项 NLL）与三家炸弹分布 `[B, 3, 13]`（正样本加权 BCE），仅在 PPO 训练期回传梯度重塑主干隐信息表征，推理与搜索热路径默认跳过。
- **跨代前向兼容**：[fiend/models/checkpoint.py](../fiend/models/checkpoint.py) 自动反推任意 checkpoint 维度并在前向自动做前缀/尾部切片，支持 v1（`802d / L=24 / GRU`）与 v2（`886d / L=64 / Transformer`）在同一个 `VecEnv` 中直接复式对抗。
- **`ActionHead`（对变长 $N$ 个候选并行执行）**：GPU 实时展开 20B 动作特征 → 2 层 `MLP(256)` 得 $z_a$ → 特征调制融合 $\text{MLP}_{\text{score}}(z_s[e_i] \odot z_a,\ z_a) \to f_\theta(s, a)$。
- **退火式组内变体数对数先验**：
  $$\text{logit}_{\text{eff}}(s, a) = f_\theta(s, a) - \tau \ln C_s(a.\text{logic})$$
  初始 $\tau = 1.0$ 保证所有唯一逻辑牌型 $M_{\text{logic}}$（最多 269 个）获得严格均匀的 $1/K$ 初始探索概率；前 `2M` 决策步线性退火至 $\tau = 0.0$，保持渐近策略 100% 零偏置。
- **归一化逻辑牌型边际熵**：用 `scatter_add` 按 `logic_group_ids` 聚合逻辑牌型边际概率 $P(M_j \mid s)$ 并除以 $\ln K$，使熵严格落在 $[0, 1]$ 且对同逻辑牌型内物理变体拆分梯度恒为 0。

### 3.2 BCE `OracleCritic` 与概率空间 GAE($\lambda$)
- 共享 `OracleCritic`（`2.34M` 参数）直接预测当前行动方所属阵营的获胜概率 $\hat{p} = \sigma(\text{logit}_p) \in (0, 1)$，与零和期望回报成仿射映射：$\hat{V}_{\text{LL}} = (2\hat{p} - 1) \cdot 3M$，$\hat{V}_{\text{P}} = (2\hat{p} - 1) \cdot M$。
- 在概率空间按**全局决策步序列**计算阵营符号对齐的 $\gamma = 1.0$、$\lambda = 0.97$ GAE($\lambda$)（`GlobalEpisodeGAETracker`）：复用每步已计算的 `OracleCritic` 估值（含历史池冻结对手步）统一折算到地主视角 $p_t^{\text{LL}}$ 做全局后向传播，再按席位分发 $(A_t, p_t^{\text{target}})$；Rollout 截断处按实时叫分倍率与两阵营零和关系自举，自举目标 $p_t^{\text{target}} = \hat{p}_t + A_t^{(p)}$ 严格满足凸组合约束 $p_t^{\text{target}} \in [0, 1]$，直接以 `BCEWithLogitsLoss` 训练。

### 3.3 动作预算分桶、永久锚点池与 Mode-3 多风格拟人池
- PPO 经验池按 20 字节紧凑格式存储，Minibatch 按 `max_actions_per_minibatch = 65,536` 动态装桶，杜绝极端多王局面触发显存尖峰。
- 历史对手池（[league.py](../fiend/rl/league.py)）拆分为**永久锚点 + 近窗 + Reservoir 蓄水池**，配合双冻结槽位彻底消除跨 Rollout 局中换脑，并对自博弈 / 历史池 / `mode 3` 人类桌三桶各自独立做 Advantage 归一化。
- 可选 **`mode 3` 单席位多风格拟人池**（[human_pool.py](../fiend/rl/human_pool.py)）：在 GPU 上零循环向量化执行多风格性格偏置（`Bomber / Hoarder / Selfish / SmallFirst` + `HeuristicBot` + 域随机化与激进叫分），让单名现役 `FIEND` 同时训练“1v3 剥削人类对手”与“带非理想人类队友配合”，且 `OracleCritic` 严格只在纯自博弈样本上更新，避免叶子估值漂移。

---

## 4. 二期单轮叫分与联合微调

1. **蒙特卡洛预热**：利用冻结一期 BCE `OracleCritic` 对每条 25 张私有手牌补全 $K=6$ 次未知 83 张牌，计算“拿底牌做地主 vs 做农民”的期望收益差，并加入二次风险厌恶项 $-\alpha b^2$（默认 $\alpha = 0.14$）生成平滑四档预热标签。
2. **Rao-Blackwell 方差缩减与持久化无偏缓冲**：`BidRolloutBuffer` 跨 Rollout 持久化保存进行中牌局的叫分记录（消除截断短局幸存者偏差），并在进入出牌第 1 手时记录 `OracleCritic` 零和期望得分 $\hat{R}_p^{\text{oracle}}$，以 `0.5 * R_terminal + 0.5 * R_oracle_turn1` 混合回报大幅降低叫分梯度方差。
3. **两段式大 Batch 训练**：每攒满 $\ge 2,048$ 条已结算非强制叫分样本更新一次 `BiddingNet`；前 60 轮冻结一期出牌权重专训叫分，后 140 轮以极低学习率（`actor_lr = 3e-5`）与叫分倍率权重 $M \in \{1, 2, 3\}$ 联合精调，并采用 **4 座位轮转同牌复式评测**（同策略对抗方差严格为 0）进行客观验收。

---

## 5. 显式对手手牌推断与推理期搜索架构

为在不破坏纯不完美信息约束的前提下进一步释放已训 `SeatActor` 与全知 `OracleCritic` 的潜力，系统引入三阶段推理期增强流水线：

### 5.1 `BeliefNet`（显式对手暗牌后验网络，v1 `2.40M` / v2 `6.15M` 参数）
- **输入**：与策略网络完全一致的不完美信息观测 `state_feats(886)`（含四家叫分历史与 8 类过牌负信息）+ `history_raw(22B × L)`（零未来/私有信息泄露）。
- **结构**：v2 采用 2 层 Pre-LN Transformer `HistoryEncoder(128, L=64)` + 4 层 Pre-LN `ResMLP(768)`，输出双头预测：
  - **归属分布头** `ownership_logits [B, 15, 3]`：预测每个点数 $r$ 的单张未见牌落入相对下家/对家/上家的条件概率 $q_{r,j}$，以真实对手张数 $y_{j,r}$ 加权的多项负对数似然训练；
  - **边际张数头** `count_logits [B, 3, 15, 9]`：预测三家各点数持有 $0..8$ 张的边际分布（大小王自动屏蔽 $3..8$ 非法档位），直接聚合为单点期望张数与炸弹威胁概率 $P(y_{j,r} \ge 4)$。
- **在线自博弈监督**：[scripts/train_belief.py](../scripts/train_belief.py) 复用 `VecEnv(include_oracle=True)` 由现役策略自博弈生成无上限样本流，从 `oracle_feats` 末尾 324 维直接提取精确对手手牌标签。
- **内置辅助信念头复用（`AuxSearchV2`，零额外模型）**：当 `SeatActor` 启用 `use_aux_belief=True` 且未显式传入外部 `BeliefNet` 时，`BeliefSearchEngine` / `BeliefSearchBot` 直接在根节点单次 `forward_with_backbone` 产出的 `backbone_h` 上经轻量 `aux_own_head` 产出 `[B, 15, 3]` 暗牌后验，消除分布偏移并省去独立 `BeliefNet` 推理与显存开销。

### 5.2 C++20 零拒绝加权确定化、`Batched4SeatActor` 与两阶段连续减半搜索
- **公开底牌确定性硬约束、双王叫分硬上限与残差条件后验修正**：当行动方为农民时，先从公开 `bottom_cards` 与地主已出牌 `played_cards[ll]` 推导出 100% 必定仍在地主手中的下界 $k_r = \text{known\_ll}[r] = \min(\max(0, \text{bottom}[r] - \text{played}_{\text{LL}}[r]), U_r)$ 并先行锁入地主模拟手牌；同时将总边际后验折算为剩余未知牌的条件残差后验 $\hat{y}_{r, \text{LL}}^{\text{rem}} = \max(0, U_r q_{r, \text{LL}} - k_r)$ 并归一化后再传入 `sample_belief_worlds`，杜绝底牌双重计入偏差。在 `STANDARD` 模式下，依据“双王必叫 3 分”规则对所有表态过 `0/1/2` 分的对手施加严格剩余王数硬上限 `max_wild_cap`（优先分配大小王实现零拒绝满足）。
- **单遍 $O(N_{\text{unseen}})$ 零拒绝采样与暗炸弹聚类保留（`sample_belief_worlds`）**：在分完大小王后、逐张分配自然牌前，接入 `BeliefNet` 或经贝叶斯去偏（$-\ln 6$）的 `SeatActor.aux_bomb_head` 校准炸弹概率 `bomb_probs [3, 13]`，按超额触发概率预先锁入 4 张暗炸弹团簇，再将剩余未知牌逐张分配给仍有空位的对手 $j$（抽样权重 $w_j = \max(10^{-4},\; q_{r,j}) \cdot \frac{c_j}{\text{init\_rem}_j}$），在严格保证 **100% 牌张守恒**与**精确余牌数**的同时避免逐张独立抽样打碎对手暗炸弹。
- **4 席位融合批量前瞻（`Batched4SeatActor` + 锁页内存 + 静态线程池）**：
  - [fiend/models/batched_actor.py](../fiend/models/batched_actor.py) 将 4 个 `SeatActor` 权重预转为 BF16 并堆叠为 `[4, ...]` 张量；每 ply 仅做一次锁页 H2D 传输、一次特征解包、纯 CPU 席位分桶（零 `torch.nonzero` 隐式同步）、一次 `[4, ...]` `cuBLAS bmm` + 批量 `SDPA`（4 席位 Pre-LN Transformer 单 ply 仅 **`5.78 ms`**，比 4× `nn.GRU-2L` 快 **5.3×**）以及一次 D2H 同步；
  - 进程级常驻线程池（`SearchThreadPool`，通过 Python `atexit` 钩子在解释器正常关闭时释放，规避 Windows `DllMain` 死锁）并行执行 C++ 世界步进与特征编码。
- **两阶段连续减半搜索（Successive Halving）**：
  - 当 Top-1 策略概率 $\ge 0.97$ 且未进入残局时自适应跳过搜索；
  - 当候选数 $> 3$ 时，Stage 1 用 `(K=12, W=16, D=4)` 宽扫全候选，淘汰明显劣着后将算力集中到前 3 名决赛候选跑 Stage 2 `(W=64, D=8)`（公共随机数 CRN 显著压低动作间方差），按截断先验融合打分选出最优解（中盘 $\beta = 0.01$、残局求解占比 $\ge 80\%$ 时降为纯平局打破权重 $\beta_{\text{eg}} = 0.002$，先验下限 $p_{\min} = 0.02$ 避免极低先验漏杀被压制）：
    $$\hat{Q}(s, a_k) = \frac{1}{W}\sum_{w=1}^{W} V_{\text{leaf}}\!\left(\text{Rollout}_D(s_w, a_k)\right) + \beta \ln \max\!\left(p_{\min},\; P_\theta(a_k \mid s)\right)$$
  - 在 RTX 5070 Ti 上，v2/v3 大模型（`6.33M` 参数、`L=64`）全流程搜索单次约 **`52.4~60.9 ms`**（全步均值 **`14.9~15.7 ms`**）；此外支持零开销风险/节奏聚合开关（`risk_mode = neutral / cvar / optimistic / adaptive` 与 `tempo_shed_weight`），可在保持高手水准的同时自由切换稳健防炸、搏命激进或顺稳逆搏等棋风。

### 5.3 C++ 残局精确 Alpha-Beta 求解器（`EndgameSearcher`，可选开关）
- 当显式启用 `use_endgame_solver=True` 且四家总余牌 $\le 32$ 时，由线程池并发调用 `thread_local EndgameSearcher` 对每个采样世界执行全知明牌两阵营零和精确胜负求解（`+1` 地主必胜 / `-1` 农民必胜 / `0` 触及节点预算回退至神经网络前瞻）。
- 采用 **72 字节零堆分配 POD `EndgameBoard`** 与 **64 层预分配动作缓冲**（彻底消除递归拷贝 `GameState::history` 的堆分配开销），内置 **131,072 槽时间戳置换表**（记录最佳反制着法 `best_sig` 用于着法重排）、杀手启发式（Killer Moves）、历史启发式、一步清空直胜剪枝与残牌队友放走优先排序。
- **默认关闭说明**：常规不完美信息实战中默认 `use_endgame_solver=False`。实测消融（见 [benchmarks.md](benchmarks.md) 第 5.5 节）表明，明牌 Minimax 会引入策略融合偏差（Strategy Fusion，假设三名农民彼此明牌透视配合）并受限于 `endgame_max_vol_wild=1` 截断，直接用不完美信息 8-ply `Batched4SeatActor` 前瞻反而胜率更高且略快；该求解器保留供明牌残局题与复盘分析通过 `--endgame` 显式开启。
