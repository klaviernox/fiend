## 1. 基础常量与牌堆编码

### 1.1 玩家与阵营

- **玩家集合**：$P = \{0, 1, 2, 3\}$，出牌顺序按索引递增循环：$p_{\text{next}} = (p + 1) \bmod 4$（对应逆时针）。
- **阵营划分**：1 名地主 $p_L \in P$，3 名农民 $P \setminus \{p_L\}$。

### 1.2 点数编码（Rank Space）

由于花色不影响牌型与大小，两副牌（108 张）压缩为 **15 维非负整数向量** $c \in \mathbb{Z}_{\ge 0}^{15}$，最大上限向量为 $c_{\max}$：

| **索引 r**             | **0** | **1** | **2** | **3** | **4** | **5** | **6** | **7** | **8** | **9** | **10** | **11** | **12** | **13**     | **14**     |
| ---------------------- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ------ | ------ | ------ | ---------- | ---------- |
| **牌面**               | `3`   | `4`   | `5`   | `6`   | `7`   | `8`   | `9`   | `10`  | `J`   | `Q`   | `K`    | `A`    | `2`    | `小王(SJ)` | `大王(BJ)` |
| **上限 $c_{\max}[r]$** | 8     | 8     | 8     | 8     | 8     | 8     | 8     | 8     | 8     | 8     | 8      | 8      | 8      | 2          | 2          |

- **自然牌集合**：$\mathcal{N} = \{0, 1, \dots, 12\}$（对应 `3` 到 `2`）。
- **百搭牌集合**：$\mathcal{W} = \{13, 14\}$（对应 `SJ`, `BJ`）。定义某手牌中的百搭总数为 $w(c) = c[13] + c[14]$，自然牌总数为 $n(c) = \sum_{r=0}^{12} c[r]$。

### 1.3 顺子序列映射（Sequence Space）

连对、三顺及蝴蝶翅膀的连续性与大小排序，统一映射到 **14 位线性序列数组** `SEQ`（索引 $s \in \{0, 1, \dots, 13\}$，左小右大）：

Plaintext

```
SEQ_IDX:   0   1   2   3   4   5   6   7   8   9  10  11  12  13
CARD:      A   2   3   4   5   6   7   8   9  10   J   Q   K   A
RANK_IDX: 11  12   0   1   2   3   4   5   6   7   8   9  10  11
```

- **防重用约束**：任意单个连续序列 $[s_{\text{start}}, s_{\text{start}} + k - 1]$ 必须满足 $0 \le s_{\text{start}}$ 且 $s_{\text{start}} + k - 1 \le 13$，且 **长度 $k \le 13$**（禁止同时包含 `SEQ[0]` 与 `SEQ[13]` 两个 `A`）。

## 2. 动作与逻辑牌型定义

由于百搭牌在自由出牌时存在多义性，一个合法出牌动作必须定义为 **物理牌 + 逻辑牌型** 的二元组：

$$a = (c_{\text{phys}},\ M_{\text{logic}})$$

其中 $c_{\text{phys}} \in \mathbb{Z}_{\ge 0}^{15}$ 为实际消耗的物理牌向量，$M_{\text{logic}} = (\text{type},\ \text{rank},\ \text{length})$ 为声明的逻辑牌型。

### 2.1 牌型枚举与构成规则

| **枚举 type**     | **中文名**     | **逻辑结构要求**                                             | **length (k 或总张数)** | **rank 取值定义**                            |
| ----------------- | -------------- | ------------------------------------------------------------ | ----------------------- | -------------------------------------------- |
| `PASS`            | 过牌           | $c_{\text{phys}} = \mathbf{0}$（仅 `last_move != None` 跟牌态合法；自由出牌禁止） | `0`                     | `0`                                          |
| `SINGLE`          | 单张           | 1 张任意牌                                                   | `1`                     | 点数索引 $r \in [0, 14]$                     |
| `PAIR`            | 对子           | 2 张同点数牌（含双小王、双大王；**禁止**一大一小王）         | `2`                     | 点数索引 $r \in [0, 14]$                     |
| `TRIPLE`          | 三张           | 3 张同点数自然牌                                             | `3`                     | 点数索引 $r \in [0, 12]$                     |
| `TRIPLE_PAIR`     | 俘虏（三带二） | 3 张同点数自然牌 $r_1$ + 2 张同点数自然牌 $r_2$（$r_1 \neq r_2$） | `5`                     | 三张点数 $r_1 \in [0, 12]$                   |
| `PAIR_STRAIGHT`   | 连对           | `SEQ` 上连续 $k$ 个点数的对子                                | $k \in [3, 13]$         | 起始序列索引 $s \in [0, 14-k]$               |
| `TRIPLE_STRAIGHT` | 三顺（飞机）   | `SEQ` 上连续 $k$ 个点数的三张                                | $k \in [2, 13]$         | 起始序列索引 $s \in [0, 14-k]$               |
| `BUTTERFLY`       | 蝴蝶（双飞）   | 主体：`SEQ` 上连续 $k$ 个三张；翅膀：`SEQ` 上连续 $k$ 个对子（禁止带散对；允许主体与翅膀部分或完全重叠，含 $s_{\text{wing}} = s_{\text{body}}$） | $k \in [2, 6]$          | 主体起始索引 $s_{\text{body}} \in [0, 14-k]$ |
| `BOMB`            | 炸弹           | $m$ 张同点数自然牌                                           | $m \in [4, 12]$         | 点数索引 $r \in [0, 12]$                     |
| `JOKER_BOMB`      | 天王炸         | 2 张小王 + 2 张大王                                          | `4`                     | `0`（唯一最大，压制一切炸弹）                |

> **注**：本规则**无单顺**、无三带一、无四带二。`BUTTERFLY` 的总张数为 $5k$，因地主最多 33 张牌，故 $k_{\max} = \lfloor 33/5 \rfloor = 6$。

### 2.2 偏序比较规则（`beats(M_new, M_last)`）

当桌面存在上家牌型 $M_{\text{last}} \neq \emptyset$ 时，新牌型 $M_{\text{new}}$ 能压制 $M_{\text{last}}$ 当且仅当满足以下条件之一：

1. $M_{\text{new}}.\text{type} = \text{JOKER\_BOMB}$。
2. $M_{\text{new}}.\text{type} = \text{BOMB}$ 且 $M_{\text{last}}.\text{type} \notin \{\text{BOMB}, \text{JOKER\_BOMB}\}$。
3. $M_{\text{new}}.\text{type} = M_{\text{last}}.\text{type} = \text{BOMB}$，且：
   - $M_{\text{new}}.\text{length} > M_{\text{last}}.\text{length}$，或
   - $M_{\text{new}}.\text{length} = M_{\text{last}}.\text{length}$ 且 $M_{\text{new}}.\text{rank} > M_{\text{last}}.\text{rank}$。 *(软炸与硬炸同张数同点数视为相等，互不能压。)*
4. $M_{\text{new}}.\text{type} = M_{\text{last}}.\text{type} \notin \{\text{BOMB}, \text{JOKER\_BOMB}\}$，且 $M_{\text{new}}.\text{length} = M_{\text{last}}.\text{length}$ 且 $M_{\text{new}}.\text{rank} > M_{\text{last}}.\text{rank}$。

## 3. 百搭（赖子）合法性判定协议

给定手牌 $h$，一个物理出牌向量 $c_{\text{phys}}$ 能够合法映射为逻辑牌型 $M_{\text{logic}}$，必须**同时满足**以下 4 条充要条件：

1. **手牌包含**：$\forall r \in [0, 14],\ 0 \le c_{\text{phys}}[r] \le h[r]$。

2. **纯王不百搭**：若 $n(c_{\text{phys}}) = 0$（不含任何自然牌），则 $c_{\text{phys}}$ **只能**按本色构成以下 5 种之一：

   - 单小王 `SINGLE(13)`、单大王 `SINGLE(14)`
   - 双小王 `PAIR(13)`、双大王 `PAIR(14)`
   - 四王 `JOKER_BOMB` *(其余如 1大1小、2大1小、1大2小 均非法。)*

3. **目标需求存在性匹配**：若 $n(c_{\text{phys}}) \ge 1$：

   - **王牌本色隔离**：$M_{\text{logic}}$ **不可**为 `PASS` 或纯王牌型（即禁止 `SINGLE(13)`、`SINGLE(14)`、`PAIR(13)`、`PAIR(14)`、`JOKER_BOMB`）。

   - **比较等价类目标集 $\mathcal{T}(M_{\text{logic}})$**：$M_{\text{logic}}$ 定义的是压制比较等价类，设其对应的理想自然牌需求向量集合为 $\mathcal{T}(M_{\text{logic}}) \subset \mathbb{Z}_{\ge 0}^{13}$（不含王）：
     - 对 `SINGLE`、`PAIR`、`TRIPLE`、`PAIR_STRAIGHT`、`TRIPLE_STRAIGHT`、`BOMB`，$|\mathcal{T}(M_{\text{logic}})| = 1$（需求向量唯一）；
     - 对 `TRIPLE_PAIR(r_1, 5)`，$\mathcal{T}(M_{\text{logic}})$ 包含所有“3 张 $r_1$ + 2 张 $r_2$（$r_2 \in [0, 12] \setminus \{r_1\}$）”共 12 个需求向量；
     - 对 `BUTTERFLY(s_body, k)`，$\mathcal{T}(M_{\text{logic}})$ 包含所有“主体 $[s_{\text{body}}, s_{\text{body}}+k-1]$ 各 3 张 + 翅膀 $[s_{\text{wing}}, s_{\text{wing}}+k-1]$ 各 2 张（$s_{\text{wing}} \in [0, 14-k]$，允许部分重叠及 $s_{\text{wing}} = s_{\text{body}}$ 完全重叠）”共 $14 - k$ 个需求向量。

   - **存在合法填补**：必须**存在至少一个** $c_{\text{target}} \in \mathcal{T}(M_{\text{logic}})$ 同时满足：
     - **无溢出**：$\forall r \in [0, 12],\ c_{\text{phys}}[r] \le c_{\text{target}}[r]$（允许保留手牌中的自然牌而强行用百搭牌顶替，即允许 $c_{\text{phys}}[r] < \min(h[r], c_{\text{target}}[r])$）；
     - **百搭精确填补**：

       $$\sum_{r=0}^{12} \big(c_{\text{target}}[r] - c_{\text{phys}}[r]\big) = w(c_{\text{phys}})$$

4. **物理上限守恒**：在 `BUTTERFLY` 允许主体与翅膀部分或完全重叠的场景下，任意自然点数 $r$ 的物理自然牌使用量受手牌限制（自然 $\le 8$），且逻辑总需求 $c_{\text{target}}[r]$ 可达 $5$（例如 `333444+4455` 中点数 `4` 需 5 张，或完全重叠 `333444+3344` 中点数 `3`、`4` 各需 5 张），但炸弹的逻辑张数 $m$ 上限为 $12$（最多 8 自然 + 4 王）。

> **多义性与等价类去重说明**：
> - **跨逻辑牌型多义性**：若同一物理牌 $c_{\text{phys}}$ 在自由出牌时满足多个不同 $M_{\text{logic}}$（如 `3344 + 2王` 既满足 `PAIR_STRAIGHT(3, 3)` 也满足 `TRIPLE_STRAIGHT(3, 2)`），它们在动作空间中属于**不同的合法动作**，由策略网络自主选择。
> - **同逻辑牌型去重**：若同一 $(c_{\text{phys}}, M_{\text{logic}})$ 能匹配 $\mathcal{T}(M_{\text{logic}})$ 中的多个 $c_{\text{target}}$（如 `333 + 2王` 作为 `TRIPLE_PAIR(0, 5)` 可匹配任意 $r_2 \neq 0$ 的对子），在动作空间中**仅视为 1 个唯一动作**，不按被遮蔽的副牌点数重复展开。

## 4. 博弈状态机与流转

### 4.1 状态数据结构（Engine State）



```python
class GameState:
    phase: str                   # "BIDDING" | "PLAYING"
    hands: int[4][15]            # 4名玩家当前手牌（私有）
    bottom_cards: int[15]        # 8张底牌（确定地主后公开）
    highest_bid: int             # 当前最高叫分（0..3，RANDOM模式下固定为 1）
    highest_bidder: int          # 当前最高叫分者索引（无则为 -1）
    bidding_turns: int           # 已完成叫分表态的人数（0..4）
    landlord: int                # 地主索引 0..3（叫分阶段为 -1）
    current_player: int          # 当前行动玩家 0..3
    last_move: Optional[Move]    # 桌面当前待压制的逻辑牌型（自由出牌时为 None）
    last_player: int             # 打出 last_move 的玩家索引
    pass_count: int              # 连续 PASS 次数（0..3）
    played_cards: int[4][15]     # 各玩家历史已出物理牌累计
    history: List[Action]        # 完整出牌历史序列
    done: bool                   # 终局标志
    winner_team: Optional[str]   # "LANDLORD" | "PEASANTS"
```

### 4.2 阶段流转

1. **发牌阶段（Deal）**：将 108 张牌随机洗牌，前 100 张均分给 4 名玩家（每人 25 张），剩余 8 张存入 `bottom_cards`（此时未公开）。
2. **叫分阶段（Bidding，单轮机制）**：
   - **先手决定**：首局随机翻 1 张明牌（或随机指定座位）确定先手；后续局由上一局第一个出完牌的赢家先叫。
   - **单轮流转与动作集合**：从先手起按逆时针顺序依次表态，**每人最多表态 1 次**。动作集合为 `{0(不叫), 1, 2, 3}`，非零叫分必须严格大于当前 `highest_bid`，或选择 `0`。
   - **强制规则**：若当前叫分玩家手牌满足 $w(h_p) \ge 2$（双王及以上），其唯一合法动作为 `3`。
   - **终止与确定地主**：
     - 一旦有玩家叫 `3`，立即结束叫分，该玩家成为 `landlord`（`highest_bid = 3`）；
     - 若 4 人均完成 1 次表态且无人叫 `3`：若 `highest_bid > 0`，则 `highest_bidder` 成为 `landlord`；若 4 人均叫 `0`（无人叫分），默认按实战规则**由首叫玩家以 `1` 分成为地主**（引擎同时提供 `force_first_bidder_on_passout=False` 兼容开关以支持旧版流局重发）。
   - **底牌交接**：确定 `landlord` 后，8 张 `bottom_cards` 向全员公开并并入 `hands[landlord]`（地主初始 33 张），状态切入 `"PLAYING"`。
   - *(RL 训练开关)*：支持 `bidding_mode = "RANDOM"`，跳过叫分直接随机指定 `landlord`，设 `highest_bid = 1`，并将 `bottom_cards` 公开并入其手牌。
3. **出牌阶段（Playing）**：
   - 初始设置 `current_player = landlord`，`last_move = None`，`pass_count = 0`。
   - **合法动作约束**：
     - 当 `last_move == None`（自由出牌态）：**禁止 `PASS`**，可出任意满足第 3 节协议的非 `PASS` 动作；
     - 当 `last_move != None`（跟牌态）：允许 `PASS`，或出满足第 3 节协议且 `beats(a.M_logic, last_move) == True` 的动作。
   - 若动作 $a$ 为 `PASS`：`pass_count += 1`。若 `pass_count == 3`，清空桌面（`last_move = None`, `pass_count = 0`），下一手牌权归 `last_player`（进入自由出牌态）。
   - 若动作 $a$ 非 `PASS`：扣除物理牌 `hands[p] -= a.c_phys`，累加 `played_cards[p] += a.c_phys`，更新 `last_move = a.M_logic`，`last_player = p`，`pass_count = 0`，`current_player = (p + 1) % 4`。
4. **终局与奖励（Terminal & Reward）**：
   - 任意玩家满足 $\sum_{r=0}^{14} h_p[r] = 0$ 时，`done = True`，该玩家所属阵营获胜。
   - **4 人严格零和奖励**：设叫分底分倍率 $M = \text{highest\_bid} \in \{1, 2, 3\}$（`RANDOM` 模式下 $M = 1$）：
     - 地主获胜：$R_{\text{landlord}} = +3M$，每名农民 $R_{\text{peasant}} = -M$（4 人总和 $\sum R_p = 0$）；
     - 农民获胜：$R_{\text{landlord}} = -3M$，每名农民 $R_{\text{peasant}} = +M$（4 人总和 $\sum R_p = 0$）。
     - *(注：在 `RANDOM` 模式下仅训练出牌网络时，$M=1$ 等价于纯胜负目标；接入叫分训练时乘上 $M$ 可保证叫分 `{1, 2, 3}` 的风险与收益严格对齐。)*

## 5. 编码单元测试边界用例（Sanity Check）

在实现完合法动作生成器后，建议用以下 8 组边界用例做回归测试：

1. **纯王限制**：手牌 `[SJ:1, BJ:1]`，自由出牌合法动作仅含 `SINGLE(SJ)` 和 `SINGLE(BJ)`，**不可**出 `PAIR`。
2. **序列极值**：`AA2233` 小于 `223344`；`QQKKAA` 合法；`KKAA22` 非法；14 连对（同时含头尾 `A`）非法。
3. **蝴蝶重叠（半重叠与完全重叠）**：手牌 `333 44444 55` 必须能生成半重叠 `BUTTERFLY(body=3..4, len=2)`；手牌 `33333 44444` 必须能生成完全重叠 `BUTTERFLY(body=3..4, len=2)`；手牌 `333 444 77 99`（无赖子）**不可**生成 `BUTTERFLY`（禁止带散对）。
4. **超长炸弹与天王炸**：手牌 `8张5 + 2SJ + 2BJ`，必须能生成 `BOMB(rank=5, len=12)` 以及 `JOKER_BOMB`；且 `JOKER_BOMB` 能压制 `BOMB(rank=2, len=12)`。
5. **软硬炸弹**：桌面为 `BOMB(rank=5, len=4)`（硬炸），手牌 `555 + SJ` 构成的 `BOMB(rank=5, len=4)`（软炸）**不可**压制。
6. **百搭多义性与等价类去重**：自由出牌时，手牌 `33 44 + 2SJ` 必须同时产出 `PAIR_STRAIGHT(334455)`、`PAIR_STRAIGHT(223344)`、`TRIPLE_STRAIGHT(333444)` 等多个不同逻辑动作；而手牌 `333 + 2SJ` 作为 `TRIPLE_PAIR(rank=3, len=5)` 只能产出 **1 个**动作（不得按 12 种虚拟对子重复生成）。
7. **留自然牌用王顶替**：跟牌态桌面为 `PAIR_STRAIGHT(334455)`，手牌 `[6:2, 7:2, 8:2, SJ:1, BJ:1]`，合法动作除纯自然牌 `667788` 外，还必须包含 `66778 + SJ`、`66778 + BJ`、`6677 + SJ + BJ` 等留自然牌用王替代的物理出法。
8. **自由出牌禁 PASS**：`last_move == None` 时合法动作集中**不含** `PASS`；`last_move != None` 时合法动作集中**必含** `PASS`。