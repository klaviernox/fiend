# FIEND Live Advisor 本地实时辅助接口协议

本文档面向外部网页截图 / 牌面识别项目，定义与 FIEND 常驻本地推理服务（[fiend/cli/advisor.py](../fiend/cli/advisor.py)）交互的 HTTP JSON 协议。本服务为**纯只读文字提示**，不包含任何自动点击或键鼠注入。

---

## 1. 启动本地常驻服务

启动一次加载模型到 GPU（默认 `checkpoints/fiend_v3_robust/latest.pt` + `AuxSearchV2`，单次推理约 `15 ms`）：

```powershell
python fiend/cli/advisor.py `
  --ckpt checkpoints/fiend_v3_robust/latest.pt `
  --port 8765 --device cuda --replay-dir replays/live
```

可选参数：
- `--no-search`：切为 2 ms 纯裸策略（无搜索，CPU 也可跑）；
- `--risk-mode {neutral,cvar,optimistic,adaptive}`：切换搜索棋风（均衡 / 稳健防炸 / 搏命激进 / 顺稳逆搏）；
- `--quiet`：关闭服务终端的实时文字提示打印（仅返回 JSON 给外部浮窗）。

---

## 2. 座位编号与牌张格式约定

- **座位编号（逆时针，与网页画面完全一致）**：
  - `0` = 下方（你自己）
  - `1` = 右方（下家）
  - `2` = 上方（对家）
  - `3` = 左方（上家）
- **牌张字段（`my_hand` / `bottom_cards` / `seat_table[q]`）支持任意一种写法**：
  - 空格分隔字符串：`"BJ SJ 2 2 2 9x6 4x4"`、`"A A A K K K 5 5 4 4"`、`"大王 小王 10 J Q K A"`
  - 15 维整数数组（FIEND 顺序：`[3, 4, 5, 6, 7, 8, 9, 10, J, Q, K, A, 2, SJ, BJ]`）
  - 字典：`{"BJ": 1, "SJ": 1, "2": 3, "9": 6, "4": 4}`
  - 过牌：`"PASS"` 或 `"不出"`
- **左上角自带记牌器（强烈推荐传入）**：
  - `unseen_counter_ui_order`：直接按网页左上角 `剩余` 从左到右的 15 个数字传入：`[大王, 小王, 2, A, K, Q, J, 10, 9, 8, 7, 6, 5, 4, 3]`；
  - 也可传 `unseen_counter`（FIEND 顺序或字典 `{"BJ": 1, "SJ": 1, ...}`）。
  - 传入后 FIEND 会用 `prev_unseen - cur_unseen` 与 `seat_table` 双向校验，**即便出牌区被动画遮挡或快速清空，也能 100% 无损还原对手出牌**；若某帧卡在动画半途导致校验不一致，FIEND 会原子拒收并返回 `status: "pending"`，绝不污染牌局状态。

---

## 3. 核心接口一览

### 3.1 `POST /sync_frame`（外部定时截图主入口）

外部程序按 `250～300 ms` 轮询截图（画面稳定 2 帧去抖后）POST 当前帧快照：

```json
{
  "phase": "playing",
  "my_seat": 0,
  "active_seat": 0,
  "timer_val": 24,
  "landlord": 1,
  "bid": 3,
  "bottom_cards": "A A 9 9 7 7 10 8",
  "my_hand": "BJ A A A A 6 6 6 3 3 3 2 2 K K J J 4 4 Q 8",
  "seat_bids": [0, 3, -1, -1],
  "seat_table": ["PASS", "A A A K K K 5 5 4 4", "PASS", "J J J 10 10 10 8 8 7 7"],
  "unseen_counter_ui_order": [1, 1, 5, 6, 8, 0, 3, 5, 2, 4, 2, 3, 4, 4, 8],
  "rem_counts_opt": [21, null, null, null]
}
```

- **叫分阶段**只需传 `phase: "bidding"`, `my_hand`（25 张）, `active_seat`, `seat_bids`（及可选 `first_bidder`）。
- **返回示例**：
  - 正常且轮到自己（`active_seat == 0`）：`status: "ok"`，自动附带 `recommendation`（含 `top_moves`、`win_prob`、`bomb_alerts`、`unplayed_bottom` 与排版好的 `text_hint`）；
  - 动画半帧 / 识别错漏：`status: "pending"` + `reason`（状态未修改，等下一帧重发即可）。

### 3.2 其他显式事件与容错接口

| 路由 | 方法 | 用途 |
| :--- | :---: | :--- |
| `/health` | `GET` | 检查服务状态、模型路径与 GPU 设备 |
| `/state` | `GET` | 查看 FIEND 当前追踪的四家余牌、底牌、未知牌与历史步数 |
| `/new_game` | `POST` | 显式开新局 `{ my_hand, my_seat, first_bidder }` |
| `/bid` | `POST` | 显式录入叫分 `{ seat, bid }` |
| `/set_landlord` | `POST` | 显式设置地主与底牌 `{ landlord, bid, bottom_cards, my_hand }` |
| `/play` | `POST` | 显式录入一手出牌 `{ seat, cards }` 或 `{ seat, pass: true }` |
| `/recommend` | `POST` | 随时手动触发一次建议 `{ top_n, search, risk_mode }` |
| `/undo` | `POST` | 回滚上一步状态（容错修正） |
| `/reset` | `POST` | 清空当前对局回到 `waiting` |

---

## 4. 外部项目最小 Python 调用示例

```python
import json, urllib.request

def post_frame(frame: dict, url: str = "http://127.0.0.1:8765/sync_frame") -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(frame, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))

res = post_frame({
    "phase": "bidding",
    "my_seat": 0,
    "active_seat": 0,
    "my_hand": "BJ A A A A 2 2 2 10 10 10 6 6 6 3 3 3 K K J J 4 4 Q 8",
})
if "recommendation" in res:
    print(res["recommendation"]["text_hint"])
```
