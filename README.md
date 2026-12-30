# FIEND: Fast Inference Engine for Ningbo Doudizhu

**FIEND** 是一套面向 **4 人两副牌宁波斗地主**的高性能 C++20 博弈引擎与强化学习 AI，支持完整规则（大小王全百搭、蝴蝶、超长炸弹、单轮叫分）、推理期搜索增强与终端交互对战。

---

## 核心特性

- **高性能 C++20 引擎**：完整实现宁波斗地主零剪枝规则与多核并行仿真，通过百万局压测校验。
- **四席位强化学习 AI**：覆盖出牌与单轮叫分全流程，支持自博弈训练、历史对手池与复式无偏评测。
- **对手手牌推断与搜索**：结合不完美信息手牌预测、蒙特卡洛前瞻搜索与 C++ 残局精确求解，在数十毫秒内进一步提升决策质量。
- **交互式 CLI 与透视复盘**：支持人机对战、纯 AI 观战与残局导入，可实时查看胜率曲线、Top-5 推荐与对手炸弹预警。

---

## 快速开始

```powershell
# 1) 安装依赖并编译 C++20 扩展（Windows MSYS2 示例；Linux/macOS 见 docs/guide.md）
pip install nanobind numpy tensorboard pytest
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER="C:/msys64/ucrt64/bin/g++.exe" -DPython_EXECUTABLE="<path-to-python.exe>"
cmake --build build

# 2) 运行单元测试
pytest

# 3) 启动人机对战（单文件 v3_robust 权重内置网页规则叫分与 Aux 信念头；不传 --ckpt 时回退至启发式 AI）
python fiend/cli/play.py `
  --ckpt checkpoints/fiend_v3_robust/latest.pt `
  --search --mode standard --seat 0 --xray --device cuda
```

---

## 文档导航

| 文档 | 说明 |
| :--- | :--- |
| [docs/guide.md](docs/guide.md) | 编译配置、训练命令、CLI 使用与搜索参数调优 |
| [docs/benchmarks.md](docs/benchmarks.md) | 引擎吞吐、复式 Elo、叫分与推理期搜索消融评测 |
| [docs/architecture.md](docs/architecture.md) | 系统架构图、特征编码、强化学习算法与搜索引擎设计 |
| [docs/rules.md](docs/rules.md) | 宁波斗地主形式化规则与边界用例规范 |
| [docs/live_advisor_api.md](docs/live_advisor_api.md) | 本地常驻实时提示服务（HTTP JSON 协议与截图状态同步） |
| [docs/action_space_analysis.md](docs/action_space_analysis.md) | 百万局全量动作空间分析报告 |

---

## 项目结构

```text
fiend/
├── cpp/          # C++20 核心引擎、并行环境、推理搜索与残局求解器
├── fiend/        # Python 包：模型、强化学习、搜索、评测与交互式 CLI
├── scripts/      # 训练与基准评测脚本
├── tests/        # 单元测试
├── docs/         # 规则、架构、使用指南与评测文档
└── examples/     # 残局示例文件
```
