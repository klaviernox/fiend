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

# 2) 运行全套 Python 单元测试（61 项，耗时约 22 秒）
pytest -v
```

---

## 3. FIEND v2 训练流水线

```powershell
# 1) 主干出牌长训（886d + L=64 PreLN-Transformer-2L + 768d/4blk，80% STANDARD 混合叫分，2800 轮约 10~11 小时）
python scripts/train_play.py `
  --run-name fiend_v2 --num-envs 512 --num-threads 14 `
  --history-window 64 --history-arch transformer --history-layers 2 `
  --backbone-dim 768 --num-res-blocks 4 --steps-per-seat 8192 --total-updates 2800 `
  --actor-lr 2.5e-4 --actor-lr-end 3e-5 --critic-lr 4e-4 --critic-lr-end 6e-5 `
  --ent-coef 0.015 --ent-coef-end 0.002 --decay-start-frac 0.30 `
  --standard-bid-prob 0.8 --bidder-ckpt checkpoints/bid_joint_v2/best_joint.pt `
  --eval-interval 50 --eval-anchor-ckpt checkpoints/play_v1/best_vs_heuristic.pt `
  --eval-std-ckpt checkpoints/bid_joint_v2/best_joint.pt

# 2) 叫分预热 + 两段式联合微调（自动识别 v2 模型结构，180 轮约 12 分钟，产出单文件一体化权重）
python scripts/train_bid.py `
  --run-name fiend_v2_joint --play-ckpt checkpoints/fiend_v2/latest.pt `
  --ref-bidder-ckpt checkpoints/bid_joint_v2/best_joint.pt `
  --freeze-play-updates 60 --total-updates 180 --actor-lr 1.5e-5 --critic-lr 5e-5

# 3) BeliefNet v2 在线自博弈监督训练（可选；若使用带 --use-aux-belief 的权重，搜索期可零开销复用内置头）
python scripts/train_belief.py `
  --run-name belief_v2 --play-ckpt checkpoints/fiend_v2/latest.pt `
  --bidder-ckpt checkpoints/bid_joint_v2/best_joint.pt --mode standard `
  --history-window 64 --history-arch transformer --history-layers 2 `
  --backbone-dim 768 --num-res-blocks 4 --total-steps 8000000

# 4) KataGo 风格辅助信念头续训（推理期 0 ms 额外开销，搜索期内置暗牌预测）
python scripts/train_play.py `
  --run-name fiend_v2_aux --warmstart checkpoints/fiend_v2/latest.pt `
  --use-aux-belief --aux-coef 0.25 --aux-ramp-updates 30 --aux-warmup-rollouts 2 `
  --num-envs 512 --num-threads 14 --history-window 64 --history-arch transformer `
  --history-layers 2 --backbone-dim 768 --num-res-blocks 4 --total-updates 2000 `
  --standard-bid-prob 0.8 --bidder-ckpt checkpoints/fiend_v2_joint/latest.pt `
  --prior-tau-start 0.0 --prior-tau-end 0.0

# 5) Mode-3 多风格人类混编池抗人类强化（65% 自博弈 + 15% 历史池 + 20% 拟人/启发式混编桌，保留 bidder）
python scripts/train_play.py `
  --run-name fiend_v3_robust --warmstart checkpoints/fiend_v3_joint/best_joint.pt `
  --bidder-ckpt checkpoints/fiend_v3_joint/best_joint.pt `
  --preseed-pool checkpoints/fiend_v3_joint/best_joint.pt,checkpoints/fiend_v2_aux/latest.pt,checkpoints/fiend_v2/latest.pt `
  --num-envs 512 --num-threads 14 --history-window 64 --history-arch transformer `
  --history-layers 2 --backbone-dim 768 --num-res-blocks 4 --use-aux-belief --aux-coef 0.25 `
  --standard-bid-prob 0.80 --selfplay-ratio 0.65 --human-table-ratio 0.20 `
  --human-pool-v1-ckpt checkpoints/play_v1/best_vs_heuristic.pt `
  --human-pool-v1-bid-ckpt checkpoints/bid_joint_v2/best_joint.pt `
  --total-updates 900 --actor-lr 5e-5 --actor-lr-end 1e-5 --prior-tau-start 0.0 --prior-tau-end 0.0

# 6) 两级软筛选 Search-to-Policy 蒸馏（分片落盘 + 自动门控两轮 Expert Iteration，自动保留 bidder）
python scripts/run_exit_overnight.py `
  --run-prefix fiend_v3_exit --base-ckpt checkpoints/fiend_v3_joint/best_joint.pt `
  --iter1-samples 250000 --iter2-samples 250000 --shard-size 25000

# 启动 TensorBoard 实时查看曲线
tensorboard --logdir runs
```

---

## 4. 跨代复式评测与性能基准脚本

```powershell
# 1) 跨代复式对抗（自动兼容 v1 802d/L=24 与 v2 886d/L=64 权重同场对打）
python scripts/eval_match.py `
  --agent-a checkpoints/fiend_v2_joint/latest.pt `
  --agent-b checkpoints/play_v1/best_vs_heuristic.pt `
  --mode random --num-deals 1000 --anchor-elo-b 1365.4

# 2) 完整含叫分搜索复式评测（默认连续减半 SH 12x16->3x64, D=8，纯不完美信息前瞻）
python scripts/bench_search.py `
  --play-ckpt checkpoints/fiend_v2_joint/latest.pt `
  --belief-ckpt checkpoints/belief_v2/best_belief.pt `
  --mode standard --num-deals 150

# 3) GPU 历史编码器与 Batched4SeatActor 吞吐微基准
python scripts/bench_v2_perf.py

# 4) 方案 A 拟人混战桌模拟 & 方案 B 多风险偏好搜索大师对照
python scripts/sim_persona_table.py --num-deals 60 --device cuda
python scripts/sim_search_styles.py --div-games 12 --table-deals 30 --device cuda
```

---

## 5. 交互式 CLI 与 X-Ray 透视复盘

```powershell
# 1) 人类执 0 号位完整含叫分实战（单文件 v3_robust 旗舰权重，内置网页规则叫分与 Aux 信念头，~15 ms/步）
python fiend/cli/play.py `
  --ckpt checkpoints/fiend_v3_robust/latest.pt `
  --search --mode standard --seat 0 --xray --device cuda

# 2) 纯 AI 4 席位观战复盘（2ms 裸策略直推，可不占 GPU）
python fiend/cli/play.py --ckpt checkpoints/fiend_v3_robust/latest.pt --watch --xray --device cpu

# 3) 导入自定义残局 JSON 分析（明牌残局题可加 --endgame 开启 C++ Alpha-Beta 求解）
python fiend/cli/play.py `
  --ckpt checkpoints/fiend_v3_robust/latest.pt `
  --search --endgame --puzzle examples/endgame_puzzle.json --seat 0 --xray --device cuda
```

交互模式内支持指令：`动作编号`、`p`（过牌）、`hint`（AI 支招）、`list [牌型词]`（筛选动作列表）、`xray`（热切换透视面板）、`q`（退出）。

---

## 6. 推理期搜索超参（`SH / K / W / D / EG`）调优参考

- **两阶段连续减半（默认开启，可用 `--no-sh` 关闭）**：当候选数 $> 3$ 时，Stage 1 先以 `(K=12, W=16, D=4)` 宽扫全候选，再将算力集中至前 3 名决赛候选深搜 `(W=64, D=8)`；高置信度步（Top-1 $\ge 0.97$ 且非残局）自动跳过搜索；残局高完成度下先验权重自动降为 `0.002` 纯平局裁决项，确保绝不压制精确残局解。
- **`W` (`--search-worlds`)**：平行世界数（公共随机数 CRN），控制蒙特卡洛方差（$\text{SE} \propto 1/\sqrt{W}$），在 GPU 上呈**显著亚线性**扩展。
- **`D` (`--search-depth`)**：GPU 批量 `Batched4SeatActor` 前瞻有效决策步数，控制叶子估值偏差，耗时随 `D` 近似线性增长。
- **`EG` (`--endgame` / `endgame_card_threshold`)**：可选 C++ POD Alpha-Beta 明牌残局精确求解器（**默认关闭**，避免不完美信息实战中的 Strategy Fusion 策略融合偏差）；分析明牌残局或复盘时可通过 `--endgame` 显式启用，四家总余牌不高于阈值（默认 `32`）时触发，未收束世界无缝回退至神经网络前瞻。

| 使用场景 | 推荐配置 | 实测单次搜索 / 全步耗时（v2 大模型, RTX 5070 Ti） | 说明 |
| :--- | :---: | :---: | :--- |
| **默认实战 / 复式评测** | **`SH(12×16→3×64, D=8)`（`use_endgame_solver=False`）** | **~54 ms / ~15 ms** | 覆盖 12 候选 + 2 轮不完美信息深搜，无策略融合偏差，极速无感 |
| **极限长思考（1–3s 预算）** | `SH(12×24→4×96, D=8)` | ~90–120 ms / ~22 ms | 更低采样方差，仍远低于 1 秒上限；明牌残局题可另加 `--endgame` |
