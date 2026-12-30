from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from fiend import encode_bidding_feature, encode_history_raw, encode_state_feature
from fiend.cli.play import RANK_NAMES, format_hand, format_move
from fiend.live.session import LiveTableSession
from fiend.models import load_checkpoint_bundle
from fiend.search import BeliefSearchConfig, BeliefSearchEngine


_REL_SEAT_LABELS = ("自己", "右家(下家)", "对家(上)", "左家(上家)")


class LiveAdvisorEngine:
    """Resident GPU/CPU inference & text-hint engine for live Ningbo Doudizhu assistance.

    Loads a single all-in-one FIEND checkpoint (default `fiend_v3_robust/latest.pt` containing
    web-rule BiddingNet + 4x SeatActor with built-in Aux Belief + OracleCritic) once, then
    answers bidding & play recommendation queries in ~2 ms (bare) or ~15 ms (AuxSearchV2).
    """

    def __init__(
        self,
        ckpt_path: str = "checkpoints/fiend_v3_robust/latest.pt",
        device: str = "cuda",
        use_search: bool = True,
        risk_mode: str = "neutral",
        num_worlds: int = 64,
        rollout_depth: int = 8,
        num_threads: int = 12,
        use_bf16: bool = True,
    ) -> None:
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_bf16 = use_bf16 and (self.device.type == "cuda")
        self.bundle = load_checkpoint_bundle(ckpt_path, device=self.device)
        self.ckpt_path = str(ckpt_path)
        self.history_window = int(self.bundle.payload.get("history_window", 64))
        self.use_search = bool(use_search) and (self.bundle.critic is not None)
        self.search_engine: Optional[BeliefSearchEngine] = None

        if self.bundle.critic is not None:
            scfg = BeliefSearchConfig(
                num_worlds=num_worlds,
                rollout_depth=rollout_depth,
                use_endgame_solver=False,
                use_actor_aux_belief=True,
                use_bomb_clustering=True,
                risk_mode=risk_mode,
                history_window=self.history_window,
                num_threads=num_threads,
                use_bf16=self.use_bf16,
            )
            self.search_engine = BeliefSearchEngine(
                self.bundle.actors,
                self.bundle.critic,
                belief_net=None,
                cfg=scfg,
                device=self.device,
            )

    @torch.no_grad()
    def recommend(
        self,
        session: LiveTableSession,
        top_n: int = 3,
        use_search: Optional[bool] = None,
        risk_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if session.phase == "bidding":
            return self._recommend_bid(session, t0)
        if session.phase == "playing" and not session.done:
            return self._recommend_play(session, top_n=top_n, use_search=use_search, risk_mode=risk_mode, t0=t0)
        return {
            "phase": session.phase,
            "text_hint": f"[FIEND] 当前阶段={session.phase}，无需出牌建议。",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _recommend_bid(self, session: LiveTableSession, t0: float) -> Dict[str, Any]:
        st = session.to_game_state()
        lb = list(st.legal_bids())
        if len(lb) == 1:
            best_bid = int(lb[0])
            probs = [1.0 if b == best_bid else 0.0 for b in range(4)]
            reason = "双王必包，规则强制叫 3 分" if best_bid == 3 else "唯一合法叫分"
        else:
            assert self.bundle.bidder is not None, "Checkpoint has no BiddingNet"
            bf_t = torch.from_numpy(encode_bidding_feature(st)).unsqueeze(0).to(self.device)
            mk_t = torch.zeros((1, 4), dtype=torch.bool, device=self.device)
            for b in lb:
                mk_t[0, b] = True
            logits, _ = self.bundle.bidder(bf_t, mk_t)
            p_arr = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
            probs = [float(p_arr[b]) for b in range(4)]
            best_bid = int(np.argmax(p_arr))
            reason = "网页规则原生叫分网络建议"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prob_str = " | ".join(f"{b}分:{probs[b]*100:4.1f}%" for b in lb)
        text_hint = (
            f"================ [FIEND 叫分建议] ({elapsed_ms:.1f} ms) ================\n"
            f"  手牌(25张): {format_hand(session.my_hand)}\n"
            f"  推荐叫分:  【{best_bid} 分】 ({reason})\n"
            f"  各档概率:  {prob_str}\n"
            f"================================================================"
        )
        return {
            "phase": "bidding",
            "best_bid": best_bid,
            "legal_bids": lb,
            "bid_probs": probs,
            "elapsed_ms": round(elapsed_ms, 2),
            "text_hint": text_hint,
        }

    def _recommend_play(
        self,
        session: LiveTableSession,
        top_n: int,
        use_search: Optional[bool],
        risk_mode: Optional[str],
        t0: float,
    ) -> Dict[str, Any]:
        st = session.to_game_state()
        p = int(st.current_player)
        rel_seat = (p - int(st.landlord) + 4) % 4
        acts = st.legal_actions(4)
        do_search = self.use_search if use_search is None else bool(use_search)

        # Compute calibrated Aux bomb alerts (0 ms extra backbone cost)
        bomb_alerts: List[Dict[str, Any]] = []
        actor = self.bundle.actors[rel_seat]
        if getattr(actor, "use_aux_belief", False):
            sf_t = torch.from_numpy(encode_state_feature(st)).unsqueeze(0).to(self.device)
            hr, hl = encode_history_raw(st, self.history_window)
            hr_t = torch.from_numpy(hr).unsqueeze(0).to(self.device)
            hl_t = torch.tensor([hl], dtype=torch.int32, device=self.device)
            with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                bh = actor.encode_backbone(sf_t, hr_t, hl_t)
                _, bomb_t = actor.predict_aux_belief_full(bh)
            bp = bomb_t[0].cpu().numpy()  # [3, 13]
            for j in range(3):
                opp_seat = (p + 1 + j) % 4
                opp_role = "地主" if opp_seat == session.landlord else _REL_SEAT_LABELS[j + 1]
                for r in range(13):
                    prob = float(bp[j, r])
                    if prob >= 0.30:
                        bomb_alerts.append(
                            {"seat": opp_seat, "role": opp_role, "rank": RANK_NAMES[r], "prob": round(prob, 3)}
                        )
            bomb_alerts.sort(key=lambda x: -x["prob"])
            bomb_alerts = bomb_alerts[:4]

        # Immediate forced / single legal action
        if len(acts) == 1:
            a0 = acts[0]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            m_txt = "不出(PASS)" if a0.logic.is_pass() else f"{format_move(a0.logic)} | {format_hand(a0.phys)}"
            return {
                "phase": "playing",
                "used_search": False,
                "win_prob": None,
                "top_moves": [
                    {
                        "rank": 1,
                        "move_text": format_move(a0.logic),
                        "cards_text": format_hand(a0.phys),
                        "phys": list(a0.phys),
                        "policy_prob": 1.0,
                        "search_ev": None,
                    }
                ],
                "bomb_alerts": bomb_alerts,
                "unplayed_bottom": format_hand(session.unplayed_bottom_cards()),
                "elapsed_ms": round(elapsed_ms, 2),
                "text_hint": f"[FIEND] 唯一合法动作: {m_txt}",
            }

        top_moves: List[Dict[str, Any]] = []
        used_search = False
        win_prob: Optional[float] = None

        if do_search and self.search_engine is not None:
            orig_rm = self.search_engine.cfg.risk_mode
            if risk_mode is not None:
                self.search_engine.cfg.risk_mode = risk_mode
            try:
                res = self.search_engine.search_state(st, acts)
            finally:
                self.search_engine.cfg.risk_mode = orig_rm

            used_search = bool(res.used_search)
            if res.candidates:
                win_prob = float(res.candidates[0][2]) if used_search else None
                for k_i, (a_idx, pr, ev, _comb) in enumerate(res.candidates[:top_n]):
                    act = acts[a_idx]
                    top_moves.append(
                        {
                            "rank": k_i + 1,
                            "move_text": format_move(act.logic),
                            "cards_text": format_hand(act.phys),
                            "phys": list(act.phys),
                            "policy_prob": round(float(pr), 4),
                            "search_ev": round(float(ev), 4) if used_search else None,
                        }
                    )
            else:
                act = acts[res.best_action_idx]
                top_moves.append(
                    {
                        "rank": 1,
                        "move_text": format_move(act.logic),
                        "cards_text": format_hand(act.phys),
                        "phys": list(act.phys),
                        "policy_prob": 1.0,
                        "search_ev": 1.0 if (not act.logic.is_pass() and int(act.total) == sum(session.my_hand)) else None,
                    }
                )
        else:
            # Fast 2ms bare policy top-N
            from fiend.bots.stylized_bot import _pack_single_state_inputs

            sf_t, hr_t, hl_t, raw_t, hand_t, env_ids_t, gcnts_t = _pack_single_state_inputs(
                st, acts, self.history_window, self.device
            )
            with torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                logits_t = actor(sf_t, hr_t, hl_t, raw_t, hand_t, env_ids_t, gcnts_t, prior_tau=0.0)
            probs = torch.softmax(logits_t.float(), dim=-1).cpu().numpy()
            order = np.argsort(-probs)
            for k_i, a_idx_np in enumerate(order[:top_n]):
                a_idx = int(a_idx_np)
                act = acts[a_idx]
                top_moves.append(
                    {
                        "rank": k_i + 1,
                        "move_text": format_move(act.logic),
                        "cards_text": format_hand(act.phys),
                        "phys": list(act.phys),
                        "policy_prob": round(float(probs[a_idx]), 4),
                        "search_ev": None,
                    }
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        role_txt = "地主" if p == session.landlord else f"农民(相对地主+{rel_seat})"
        desktop_txt = "自由出牌" if st.last_move.is_pass() else f"P{st.last_player} {format_move(st.last_move)}"
        lines = [
            f"================ [FIEND 出牌建议 | {role_txt}] ({elapsed_ms:.1f} ms) ================",
            f"  桌面: {desktop_txt} | 四家余牌: {session.rem_counts} | 模式: {'AuxSearchV2' if used_search else '策略直推'}",
        ]
        if win_prob is not None:
            lines.append(f"  当前胜率估计: {win_prob*100:.1f}%")
        for m in top_moves:
            ev_s = f" | 搜索胜率={m['search_ev']*100:4.1f}%" if m["search_ev"] is not None else ""
            cards_s = f" -> 出牌: {m['cards_text']}" if m["cards_text"] != "(空)" else ""
            star = "★" if m["rank"] == 1 else " "
            lines.append(f"  {star} Top{m['rank']}: {m['move_text']}{cards_s} (先验={m['policy_prob']*100:4.1f}%{ev_s})")

        unplayed_b = session.unplayed_bottom_cards()
        if session.my_seat != session.landlord and sum(unplayed_b) > 0:
            lines.append(f"  [明底牌] 地主手里仍剩: {format_hand(unplayed_b)}")
        if bomb_alerts:
            al_s = " | ".join(f"P{a['seat']}({a['role']}) {a['rank']}炸 {a['prob']*100:.0f}%" for a in bomb_alerts)
            lines.append(f"  [暗炸预警] {al_s}")
        lines.append("====================================================================")

        return {
            "phase": "playing",
            "used_search": used_search,
            "win_prob": round(win_prob, 4) if win_prob is not None else None,
            "top_moves": top_moves,
            "bomb_alerts": bomb_alerts,
            "unplayed_bottom": format_hand(unplayed_b) if sum(unplayed_b) > 0 else "",
            "elapsed_ms": round(elapsed_ms, 2),
            "text_hint": "\n".join(lines),
        }
