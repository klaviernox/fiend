from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from fiend import (
    Action,
    BiddingMode,
    GameState,
    Move,
    MoveType,
    Phase,
    WinnerTeam,
    encode_bidding_feature,
    encode_history_raw,
    encode_oracle_feature,
    encode_state_feature,
)
from fiend.bots.heuristic_bot import HeuristicBot
from fiend.models.actor import SeatActor
from fiend.models.belief import BeliefNet
from fiend.models.bidder import BiddingNet, HeuristicBidder
from fiend.models.checkpoint import load_checkpoint_bundle
from fiend.models.critic import OracleCritic
from fiend.models.ragged import segmented_log_softmax
from fiend.search import BeliefSearchConfig, BeliefSearchEngine, SearchResult

RANK_NAMES = ("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "SJ", "BJ")
NAME_TO_RANK = {name: i for i, name in enumerate(RANK_NAMES)}
SEQ_NAMES = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
ROLE_NAMES = ("地主(LL)", "下家(Down)", "对家(Across)", "上家(Up)")


def format_hand(counts: List[int] | Tuple[int, ...]) -> str:
    """Format 15-dim card counts into a clean readable hand string."""
    parts = []
    for r, cnt in enumerate(counts):
        if cnt > 0:
            if cnt == 1:
                parts.append(RANK_NAMES[r])
            else:
                parts.append(f"{RANK_NAMES[r]}x{cnt}")
    return " ".join(parts) if parts else "(空)"


def format_move(m: Move) -> str:
    t = m.type
    if t == MoveType.PASS:
        return "过牌(PASS)"
    if t == MoveType.SINGLE:
        return f"单张[{RANK_NAMES[m.rank]}]"
    if t == MoveType.PAIR:
        return f"对子[{RANK_NAMES[m.rank]}]"
    if t == MoveType.TRIPLE:
        return f"三张[{RANK_NAMES[m.rank]}]"
    if t == MoveType.TRIPLE_PAIR:
        return f"俘虏(三带二)[{RANK_NAMES[m.rank]}]"
    if t == MoveType.PAIR_STRAIGHT:
        seq = "".join(SEQ_NAMES[m.rank : m.rank + m.length])
        return f"连对({m.length}连)[{seq}]"
    if t == MoveType.TRIPLE_STRAIGHT:
        seq = "".join(SEQ_NAMES[m.rank : m.rank + m.length])
        return f"飞机({m.length}连)[{seq}]"
    if t == MoveType.BUTTERFLY:
        seq = "".join(SEQ_NAMES[m.rank : m.rank + m.length])
        return f"蝴蝶({m.length}连)[主体:{seq}]"
    if t == MoveType.BOMB:
        return f"{m.length}炸[{RANK_NAMES[m.rank]}]"
    if t == MoveType.JOKER_BOMB:
        return "天王炸(4王)"
    return repr(m)


def format_action(a: Action) -> str:
    if a.logic.is_pass():
        return "过牌(PASS)"
    e_tag = f" [自愿顶王e={a.logic.voluntary_wild}]" if a.logic.voluntary_wild > 0 else ""
    return f"{format_move(a.logic)} | 出牌: {format_hand(a.phys)}{e_tag}"


def parse_cards_text(text: str) -> List[int]:
    """Parse shorthand like '3x2 4x2 5 6 SJ BJ' or '3 3 4 4 SJ' into 15-dim counts."""
    counts = [0] * 15
    for tok in text.strip().split():
        up = tok.upper()
        if "X" in up:
            r_str, c_str = up.split("X", 1)
            counts[NAME_TO_RANK[r_str]] += int(c_str)
        elif ":" in up:
            r_str, c_str = up.split(":", 1)
            counts[NAME_TO_RANK[r_str]] += int(c_str)
        else:
            counts[NAME_TO_RANK[up]] += 1
    return counts


def render_winrate_sparkline(ll_win_probs: List[float], width: int = 40) -> str:
    """Render an ASCII/Unicode sparkline of Landlord win-probability trajectory."""
    if not ll_win_probs:
        return "(暂无胜率曲线)"
    blocks = " ▁▂▃▄▅▆▇█"
    pts = ll_win_probs[-width:]
    bars = "".join(blocks[min(8, max(0, int(round(p * 8))))] for p in pts)
    return f"地主胜率曲线 ({len(ll_win_probs)}步): [{bars}] 当前={pts[-1]*100:5.1f}%"


class AIInspector:
    """Loads Play Actors, OracleCritic, and optional BiddingNet for interactive play & Top-K X-Ray."""

    def __init__(
        self,
        ckpt_path: Optional[str | Path] = None,
        device: str = "cpu",
        history_window: int = 24,
        belief_ckpt: Optional[str | Path] = None,
        use_search: bool = False,
        search_cfg: Optional[BeliefSearchConfig] = None,
    ) -> None:
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.history_window = history_window
        self.has_neural_play = False
        self.has_neural_critic = False
        self.has_neural_bidder = False
        self.has_belief_net = False
        self.has_aux_belief = False

        self.actors: List[SeatActor] = []
        self.critic: Optional[OracleCritic] = None
        self.bidder: Optional[BiddingNet] = None
        self.belief_net: Optional[BeliefNet] = None
        self.search_engine: Optional[BeliefSearchEngine] = None
        self.last_search_result: Optional[SearchResult] = None
        self.heuristic_bot = HeuristicBot(name="HeuristicBot")
        self.heuristic_bidder = HeuristicBidder(name="HeuristicBidder")
        self.prior_tau = 0.0

        if ckpt_path:
            bundle = load_checkpoint_bundle(ckpt_path, device=self.device, belief_ckpt=belief_ckpt)
            if "history_window" in bundle.payload:
                self.history_window = int(bundle.payload["history_window"])
            if bundle.actors:
                self.actors = bundle.actors
                self.has_neural_play = True
                self.has_aux_belief = all(bool(getattr(a, "use_aux_belief", False)) for a in self.actors)
                self.prior_tau = bundle.prior_tau
            if bundle.critic is not None:
                self.critic = bundle.critic
                self.has_neural_critic = True
            if bundle.bidder is not None:
                self.bidder = bundle.bidder
                self.has_neural_bidder = True
            if bundle.belief is not None:
                self.belief_net = bundle.belief
                self.has_belief_net = True
        elif belief_ckpt:
            bp = torch.load(belief_ckpt, map_location=self.device, weights_only=True)
            bsd = bp["belief"] if "belief" in bp else bp
            from fiend.models.checkpoint import build_belief_from_state_dict
            self.belief_net = build_belief_from_state_dict(bsd, device=self.device, meta=bp.get("model_config"))
            self.has_belief_net = True

        if use_search and self.has_neural_play and self.has_neural_critic and self.critic is not None:
            eff_cfg = search_cfg or BeliefSearchConfig(history_window=self.history_window)
            eff_cfg.history_window = self.history_window
            self.search_engine = BeliefSearchEngine(
                self.actors,
                self.critic,
                belief_net=self.belief_net,
                cfg=eff_cfg,
                device=self.device,
            )

    @torch.no_grad()
    def predict_landlord_win_prob(self, st: GameState) -> Optional[float]:
        """Return OracleCritic's estimated Landlord win probability in [0, 1]."""
        if not self.has_neural_critic or self.critic is None or st.phase != Phase.PLAYING:
            return None
        o_feat = torch.from_numpy(encode_oracle_feature(st)).unsqueeze(0).to(self.device)
        h_raw, h_len = encode_history_raw(st, self.history_window)
        h_t = torch.from_numpy(h_raw).unsqueeze(0).to(self.device)
        hl_t = torch.tensor([h_len], dtype=torch.int32, device=self.device)
        p_acting = float(self.critic.predict_prob(o_feat, h_t, hl_t).item())
        return p_acting if st.current_player == st.landlord else (1.0 - p_acting)

    @torch.no_grad()
    def inspect_bidding(self, st: GameState) -> Tuple[int, List[Tuple[int, float]], Optional[float]]:
        """Return (best_bid, [(bid, prob)...], expected_value)."""
        lb = list(st.legal_bids())
        if len(lb) == 1:
            return lb[0], [(lb[0], 1.0)], None

        if self.has_neural_bidder and self.bidder is not None:
            bf = torch.from_numpy(encode_bidding_feature(st)).unsqueeze(0).to(self.device)
            mask = np.zeros((1, 4), dtype=np.uint8)
            for b in lb:
                mask[0, b] = 1
            mk_t = torch.from_numpy(mask).to(self.device)
            logits, val = self.bidder(bf, mk_t)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            ranked = sorted([(b, float(probs[b])) for b in lb], key=lambda x: -x[1])
            return ranked[0][0], ranked, float(val.item())

        # Heuristic fallback
        obs_stub = {
            "hands": np.asarray([st.hands[st.current_player]], dtype=np.uint8),
            "legal_bid_masks": np.asarray([[1 if b in lb else 0 for b in range(4)]], dtype=np.uint8),
        }
        chosen = int(self.heuristic_bidder.select_bids(obs_stub, np.array([0], dtype=np.int64))[0])
        return chosen, [(b, 1.0 if b == chosen else 0.0) for b in lb], None

    @property
    def belief_label(self) -> str:
        if self.has_belief_net:
            return "外部BeliefNet"
        if self.has_aux_belief:
            return "内置Aux"
        return "均匀"

    @torch.no_grad()
    def inspect_belief(self, st: GameState) -> Optional[List[str]]:
        """Return concise opponent hand & bomb-threat summary predicted by BeliefNet or SeatActor aux head."""
        if st.phase != Phase.PLAYING:
            return None
        if not self.has_belief_net and not self.has_aux_belief:
            return None

        s_feat = torch.from_numpy(encode_state_feature(st)).unsqueeze(0).to(self.device)
        h_raw, h_len = encode_history_raw(st, self.history_window)
        h_t = torch.from_numpy(h_raw).unsqueeze(0).to(self.device)
        hl_t = torch.tensor([h_len], dtype=torch.int32, device=self.device)

        p = int(st.current_player)
        ll = int(st.landlord)
        if self.has_belief_net and self.belief_net is not None:
            pred = self.belief_net.predict_full(s_feat, h_t, hl_t)
            exp_c = pred["expected_counts"][0].cpu().numpy()   # [3, 15]
            bomb_p = pred["bomb_probs"][0].cpu().numpy()       # [3, 13]
        else:
            rel_seat = (p - ll + 4) % 4
            actor = self.actors[rel_seat]
            bb = actor.encode_backbone(s_feat, h_t, hl_t)
            own_p_t, bomb_p_t = actor.predict_aux_belief_full(bb)
            own_p = own_p_t[0].cpu().numpy()    # [15, 3]
            bomb_p = bomb_p_t[0].cpu().numpy()  # [3, 13]
            # Expected opponent card counts = unseen[r] * own_p[r, j]
            from fiend import MAX_COUNTS
            unseen = np.array(
                [
                    max(0, int(MAX_COUNTS[r]) - int(st.hands[p][r]) - sum(int(st.played_cards[q][r]) for q in range(4)))
                    for r in range(15)
                ],
                dtype=np.float32,
            )
            exp_c = (unseen[:, None] * own_p).T  # [3, 15]
        lines: List[str] = []
        for rel in range(1, 4):
            q = (p + rel) % 4
            role = ROLE_NAMES[(q - ll + 4) % 4]
            e_bj = float(exp_c[rel - 1, 14])
            e_sj = float(exp_c[rel - 1, 13])
            e_2 = float(exp_c[rel - 1, 12])
            bombs = [f"{RANK_NAMES[r]}({bomb_p[rel - 1, r]*100:.0f}%)" for r in range(13) if bomb_p[rel - 1, r] >= 0.35]
            b_str = ", ".join(bombs) if bombs else "无明显炸弹"
            lines.append(f"P{q}({role}): 预期大王={e_bj:.2f} 小王={e_sj:.2f} 2={e_2:.2f} | 炸弹预警: {b_str}")
        return lines

    @torch.no_grad()
    def inspect_play(
        self,
        st: GameState,
        actions: List[Action],
        top_k: int = 5,
    ) -> Tuple[int, List[Tuple[int, Action, float]], Optional[float]]:
        """Return (chosen_idx, top_k_list[(idx, action, prob)], ll_win_prob)."""
        self.last_search_result = None
        ll_prob = self.predict_landlord_win_prob(st)
        if len(actions) == 1:
            return 0, [(0, actions[0], 1.0)], ll_prob

        if self.search_engine is not None:
            sres = self.search_engine.search_state(st, actions)
            self.last_search_result = sres
            if sres.candidates:
                top_list = [(idx, actions[idx], ev if sres.used_search else pr) for (idx, pr, ev, _comb) in sres.candidates[:top_k]]
            else:
                top_list = [(sres.best_action_idx, actions[sres.best_action_idx], 1.0)]
            return sres.best_action_idx, top_list, ll_prob

        if self.has_neural_play:
            rel_seat = (st.current_player - st.landlord + 4) % 4
            actor = self.actors[rel_seat]

            s_feat = torch.from_numpy(encode_state_feature(st)).unsqueeze(0).to(self.device)
            h_raw, h_len = encode_history_raw(st, self.history_window)
            h_t = torch.from_numpy(h_raw).unsqueeze(0).to(self.device)
            hl_t = torch.tensor([h_len], dtype=torch.int32, device=self.device)
            hand_t = torch.tensor([st.hands[st.current_player]], dtype=torch.uint8, device=self.device)

            # Pack actions into 20B uint8 array + compute logic group counts
            n = len(actions)
            raw_arr = np.zeros((n, 20), dtype=np.uint8)
            gcnts = np.ones(n, dtype=np.int32)
            for i, a in enumerate(actions):
                raw_arr[i, :15] = a.phys
                raw_arr[i, 15] = a.total
                raw_arr[i, 16] = int(a.logic.type)
                raw_arr[i, 17] = a.logic.rank
                raw_arr[i, 18] = a.logic.length
                raw_arr[i, 19] = a.logic.pad

            i = 0
            while i < n:
                j = i + 1
                while j < n and actions[j].logic == actions[i].logic:
                    j += 1
                gcnts[i:j] = j - i
                i = j

            raw_t = torch.from_numpy(raw_arr).to(self.device)
            env_ids_t = torch.zeros((n,), dtype=torch.int64, device=self.device)
            gcnts_t = torch.from_numpy(gcnts).to(self.device)

            logits = actor(s_feat, h_t, hl_t, raw_t, hand_t, env_ids_t, gcnts_t, prior_tau=self.prior_tau)
            _, probs_t = segmented_log_softmax(logits, env_ids_t, 1)
            probs = probs_t.cpu().numpy()
            order = np.argsort(-probs)[:top_k]
            top_list = [(int(idx), actions[int(idx)], float(probs[int(idx)])) for idx in order]
            return int(order[0]), top_list, ll_prob

        # Heuristic fallback
        n = len(actions)
        raw_arr = np.zeros((n, 20), dtype=np.uint8)
        for i, a in enumerate(actions):
            raw_arr[i, :15] = a.phys
            raw_arr[i, 15] = a.total
            raw_arr[i, 16] = int(a.logic.type)
            raw_arr[i, 17] = a.logic.rank
            raw_arr[i, 18] = a.logic.length
            raw_arr[i, 19] = a.logic.pad
        obs_stub = {
            "offsets": np.array([0, n], dtype=np.int32),
            "raw_actions": raw_arr,
            "hands": np.asarray([st.hands[st.current_player]], dtype=np.uint8),
            "hand_counts": np.asarray([[sum(st.hands[q]) for q in range(4)]], dtype=np.uint8),
            "current_players": np.array([st.current_player], dtype=np.int8),
            "landlords": np.array([st.landlord], dtype=np.int8),
            "last_players": np.array([st.last_player], dtype=np.int8),
            "last_moves": np.array([[int(st.last_move.type), st.last_move.rank, st.last_move.length, 0]], dtype=np.uint8),
        }
        chosen = int(self.heuristic_bot.select_actions(obs_stub, np.array([0], dtype=np.int64))[0])
        return chosen, [(chosen, actions[chosen], 1.0)], ll_prob


def load_endgame_puzzle(st: GameState, path: str | Path) -> None:
    """Load custom endgame JSON into GameState.

    Expected JSON schema:
      {
        "hands": ["6x2 7x2 8x2 SJ BJ", "Ax2 2x2", "Kx3 3x2", "Qx2 9"],
        "bottom_cards": "3 4 5 6 7 8 9 10",
        "landlord": 0,
        "current_player": 0,
        "bid": 1
      }
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    hands = [parse_cards_text(h) if isinstance(h, str) else list(h) for h in data["hands"]]
    bottom = parse_cards_text(data.get("bottom_cards", "")) if isinstance(data.get("bottom_cards", ""), str) else list(data["bottom_cards"])
    played = None
    if "played_cards" in data and data["played_cards"] is not None:
        played = [parse_cards_text(c) if isinstance(c, str) else list(c) for c in data["played_cards"]]
    st.setup_custom_playing(
        hands,
        bottom,
        landlord=int(data.get("landlord", 0)),
        current_player=int(data.get("current_player", 0)),
        bid_val=int(data.get("bid", 1)),
        played_cards=played,
    )


def run_cli(args: argparse.Namespace) -> None:
    search_cfg = BeliefSearchConfig(
        top_k=args.search_top_k,
        sh_stage1_top_k=args.search_top_k,
        num_worlds=args.search_worlds,
        rollout_depth=args.search_depth,
        use_endgame_solver=bool(args.endgame) and (not args.no_endgame),
    )
    inspector = AIInspector(
        ckpt_path=args.ckpt or None,
        device=args.device,
        belief_ckpt=args.belief_ckpt or None,
        use_search=args.search,
        search_cfg=search_cfg,
    )
    st = GameState()
    if args.puzzle:
        load_endgame_puzzle(st, args.puzzle)
        print(f"已导入残局: {args.puzzle}")
    else:
        mode = BiddingMode.STANDARD if args.mode == "standard" else BiddingMode.RANDOM
        st.reset(args.seed, mode)

    human_seat = -1 if args.watch else args.seat
    xray_on = args.xray
    ll_curve: List[float] = []

    print("=" * 72)
    search_tag = (
        f"搜索开(K={args.search_top_k},W={args.search_worlds},D={args.search_depth},Belief={inspector.belief_label})"
        if inspector.search_engine is not None
        else f"纯策略直推(Belief={inspector.belief_label})"
    )
    print(
        f"宁波斗地主 CLI | 模型: {args.ckpt or 'HeuristicBot(内置)'} | {search_tag} | "
        f"人类座位: {'观战模式' if human_seat < 0 else f'玩家 {human_seat}'} | 透视面板: {'开' if xray_on else '关'}"
    )
    print("=" * 72)

    # 1. Bidding Phase
    while st.phase == Phase.BIDDING:
        p = int(st.current_player)
        lb = list(st.legal_bids())
        if p == human_seat:
            print(f"\n[叫分阶段] 你的手牌 ({sum(st.hands[p])}张): {format_hand(st.hands[p])}")
            print(f"当前最高叫分: {st.highest_bid} | 合法叫分: {lb}")
            if xray_on:
                _, ranked, val = inspector.inspect_bidding(st)
                prob_str = ", ".join(f"{b}分:{pr*100:.1f}%" for b, pr in ranked)
                v_str = f" | 预估期望收益={val:+.2f}" if val is not None else ""
                print(f"  [AI透视] 叫分建议: {prob_str}{v_str}")
            while True:
                raw = input("请输入叫分 (0/1/2/3, 或 xray 切换透视, q 退出): ").strip().lower()
                if raw == "q":
                    return
                if raw == "xray":
                    xray_on = not xray_on
                    print(f"透视面板已{'开启' if xray_on else '关闭'}")
                    continue
                if raw.isdigit() and int(raw) in lb:
                    bid = int(raw)
                    break
                print(f"无效输入，请从 {lb} 中选择。")
        else:
            bid, ranked, val = inspector.inspect_bidding(st)
            extra = ""
            if xray_on:
                extra = " | [透视] " + ", ".join(f"{b}分:{pr*100:.0f}%" for b, pr in ranked)
            print(f"[叫分] 玩家 {p} 选择叫 {bid} 分{extra}")
        st.step_bid(bid)

    print(f"\n>>> 地主确定: 玩家 {st.landlord} (叫分倍率 M={st.highest_bid}) | 公开底牌: {format_hand(st.bottom_cards)}")

    # 2. Playing Phase
    turn_no = 0
    while not st.done:
        turn_no += 1
        p = int(st.current_player)
        rel_role = ROLE_NAMES[(p - st.landlord + 4) % 4]
        acts = st.legal_actions()

        if len(acts) == 1:
            print(f"[第{turn_no:03d}手] 玩家 {p} ({rel_role}, 剩{sum(st.hands[p])}张) -> {format_action(acts[0])} (唯一合法动作)")
            st.step_play(acts[0], validate=False)
            continue

        ai_idx, top_k, ll_prob = inspector.inspect_play(st, acts, top_k=5)
        if ll_prob is not None:
            ll_curve.append(ll_prob)

        if p == human_seat:
            print("\n" + "-" * 72)
            cnt_line = " | ".join(
                f"P{q}({ROLE_NAMES[(q - st.landlord + 4) % 4]}):{sum(st.hands[q])}张" for q in range(4)
            )
            print(f"[第{turn_no:03d}手 轮到你] 玩家 {p} ({rel_role}) | {cnt_line}")
            print(f"桌面待压: {format_move(st.last_move)} (出牌人: {st.last_player if st.last_player >= 0 else '自由出牌'})")
            print(f"你的手牌 ({sum(st.hands[p])}张): {format_hand(st.hands[p])}")
            print(f"当前共 {len(acts)} 个合法动作。")
            if xray_on:
                if ll_curve:
                    print("  " + render_winrate_sparkline(ll_curve))
                belief_lines = inspector.inspect_belief(st)
                if belief_lines:
                    print(f"  [{inspector.belief_label} 对手手牌推断]:")
                    for bl in belief_lines:
                        print(f"    {bl}")
                sres = inspector.last_search_result
                if sres is not None and sres.used_search:
                    eg_s = f" | 残局精确求解({sres.endgame_solved_frac*100:.0f}%)" if sres.used_endgame else ""
                    print(f"  [AI 搜索评估 Top-{min(5, len(sres.candidates))} | {sres.elapsed_ms:.1f}ms{eg_s}]:")
                    for rank_i, (a_idx, pr, ev, _comb) in enumerate(sres.candidates[:5], 1):
                        print(f"    #{rank_i} [编号 {a_idx:4d}] 胜率EV={ev*100:5.1f}% (先验={pr*100:4.1f}%) -> {format_action(acts[a_idx])}")
                else:
                    print("  [AI透视 Top-5 推荐]:")
                    for rank_i, (a_idx, act, prob) in enumerate(top_k, 1):
                        print(f"    #{rank_i} [编号 {a_idx:4d}] {prob*100:5.1f}% -> {format_action(act)}")

            # Show first 20 e=0 actions as default quick menu
            e0_indices = [i for i, a in enumerate(acts) if a.logic.voluntary_wild == 0]
            print("  [常用候选 (e=0 前 20 项，输入 list <类型> 可筛选)]:")
            for idx in e0_indices[:20]:
                print(f"    [{idx:4d}] {format_action(acts[idx])}")

            while True:
                cmd = input("输入动作编号 (p=过牌, hint=AI支招, list [类型], xray=切透视, q=退出): ").strip().lower()
                if cmd == "q":
                    return
                if cmd == "xray":
                    xray_on = not xray_on
                    print(f"透视面板已{'开启' if xray_on else '关闭'}")
                    continue
                if cmd == "hint":
                    print(f"  [AI支招] 推荐编号 {ai_idx}: {format_action(acts[ai_idx])}")
                    continue
                if cmd in ("p", "pass"):
                    if acts[0].logic.is_pass():
                        chosen_idx = 0
                        break
                    print("自由出牌阶段禁止过牌！")
                    continue
                if cmd.startswith("list"):
                    parts = cmd.split()
                    flt = parts[1].upper() if len(parts) > 1 else ""
                    shown = 0
                    for idx, a in enumerate(acts):
                        if flt and flt not in repr(a.logic).upper():
                            continue
                        print(f"    [{idx:4d}] {format_action(a)}")
                        shown += 1
                        if shown >= 40:
                            print("    ... (已截断前40条，可指定更精确筛选词)")
                            break
                    continue
                if cmd.isdigit() and 0 <= int(cmd) < len(acts):
                    chosen_idx = int(cmd)
                    break
                print("无效指令，请重新输入。")
        else:
            chosen_idx = ai_idx
            print(
                f"[第{turn_no:03d}手] 玩家 {p} ({rel_role}, 剩{sum(st.hands[p])}张) -> {format_action(acts[chosen_idx])}"
            )
            if xray_on:
                if ll_curve:
                    print("  " + render_winrate_sparkline(ll_curve))
                sres = inspector.last_search_result
                if sres is not None and sres.used_search:
                    eg_s = f" | 残局求解={sres.endgame_solved_frac*100:.0f}%" if sres.used_endgame else ""
                    print(f"  [搜索 {sres.elapsed_ms:.1f}ms{eg_s}]")
                    for rank_i, (a_idx, pr, ev, _comb) in enumerate(sres.candidates[:5], 1):
                        mark = "*" if a_idx == chosen_idx else " "
                        print(f"   {mark}#{rank_i} EV={ev*100:5.1f}% (先验={pr*100:4.1f}%) -> {format_action(acts[a_idx])}")
                else:
                    for rank_i, (a_idx, act, prob) in enumerate(top_k, 1):
                        mark = "*" if a_idx == chosen_idx else " "
                        print(f"   {mark}#{rank_i} {prob*100:5.1f}% -> {format_action(act)}")

        st.step_play(acts[chosen_idx], validate=False)

    print("\n" + "=" * 72)
    winner_str = "地主阵营获胜！" if st.winner_team == WinnerTeam.LANDLORD else "农民阵营获胜！"
    print(f"对局结束！{winner_str} (出完牌玩家: P{st.winner_player}, 倍率 M={st.highest_bid})")
    print(f"四家零和结算得分: {st.rewards()}")
    if ll_curve:
        print(render_winrate_sparkline(ll_curve, width=60))
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FIEND: 宁波斗地主终端人机对战与 AI 思考透视复盘工具")
    p.add_argument("--ckpt", type=str, default="", help="模型 Checkpoint 路径 (留空则使用内置 HeuristicBot)")
    p.add_argument("--belief-ckpt", type=str, default="", help="可选 BeliefNet Checkpoint 路径")
    p.add_argument("--search", action="store_true", help="启用推理期 Belief-Guided 蒙特卡洛前瞻搜索")
    p.add_argument("--search-top-k", type=int, default=12, help="搜索评估的 Top-K 候选动作数")
    p.add_argument("--search-worlds", type=int, default=64, help="每个候选动作采样的对手手牌世界数 W")
    p.add_argument("--search-depth", type=int, default=8, help="GPU 批量前瞻步数 D")
    p.add_argument("--endgame", action="store_true", help="显式启用 C++ 残局精确 Alpha-Beta 求解器（明牌残局复盘可选，默认关闭）")
    p.add_argument("--no-endgame", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--seat", type=int, default=0, choices=[0, 1, 2, 3], help="人类玩家座位 (0..3)")
    p.add_argument("--watch", action="store_true", help="纯 AI 4 席位观战复盘模式")
    p.add_argument("--mode", type=str, default="random", choices=["random", "standard"], help="对局模式")
    p.add_argument("--seed", type=int, default=2026, help="随机发牌种子")
    p.add_argument("--puzzle", type=str, default="", help="可选残局 JSON 文件路径")
    p.add_argument("--xray", action="store_true", help="默认开启 AI 思考透视面板 (Top-5 概率 + 胜率曲线)")
    p.add_argument("--device", type=str, default="cpu", help="推理设备 (默认 cpu，避免抢占后台训练 GPU)")
    return p.parse_args()


def main() -> None:
    run_cli(parse_args())


if __name__ == "__main__":
    main()
