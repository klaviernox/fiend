from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from fiend import BiddingMode, GameState, Phase
from fiend.bots.stylized_bot import SearchTableAgent
from fiend.cli.play import format_hand, format_move
from fiend.models import load_checkpoint_bundle
from fiend.search import BeliefSearchConfig, BeliefSearchEngine
from scripts.sim_persona_table import BehaviorStats, play_single_table_game, print_behavior_table


def build_search_masters(bundle, device: torch.device, seed: int = 2026) -> Dict[str, SearchTableAgent]:
    """Construct 4 grandmaster-level search agents differing ONLY in risk/tempo world aggregation."""
    base_kw = dict(
        history_window=64,
        num_threads=12,
        use_bf16=(device.type == "cuda"),
        use_actor_aux_belief=True,
        use_endgame_solver=False,
        seed=seed,
    )
    specs = [
        ("Neutral", "均衡大师(Mean)", dict(risk_mode="neutral")),
        ("CVaR", "稳健防炸(CVaR25)", dict(risk_mode="cvar", risk_alpha=0.25, risk_weight=0.55)),
        ("Optimistic", "搏命激进(Top25)", dict(risk_mode="optimistic", risk_alpha=0.25, risk_weight=0.55)),
        ("Adaptive", "顺稳逆搏(Adapt)", dict(risk_mode="adaptive", risk_alpha=0.25, risk_weight=0.55)),
        ("Tempo", "快攻控场(Tempo)", dict(risk_mode="neutral", tempo_shed_weight=0.035, tempo_pass_penalty=0.025)),
    ]
    out: Dict[str, SearchTableAgent] = {}
    for name, label, extra in specs:
        cfg = BeliefSearchConfig(**base_kw, **extra)
        out[name] = SearchTableAgent(
            bundle.actors, bundle.critic, bundle.bidder, search_cfg=cfg, device=device, name=name, label=label
        )
    return out


def run_side_by_side_divergence(
    bundle,
    masters: Dict[str, SearchTableAgent],
    device: torch.device,
    num_games: int = 12,
    base_seed: int = 997000,
) -> None:
    """Compare all 5 grandmaster search styles on IDENTICAL states and IDENTICAL 64 worlds (same CRN seed)."""
    print("\n================ 1. 同一局面・同一64平行世界「五大搜索大师」分歧实测 ================", flush=True)
    neutral_eng = masters["Neutral"].engine
    rng = np.random.default_rng(base_seed)
    names = list(masters.keys())

    total_searched = 0
    div_counts = defaultdict(int)
    examples = []

    for g_i in range(num_games):
        st = GameState()
        st.reset(base_seed + g_i * 13, BiddingMode.STANDARD)
        while st.phase == Phase.BIDDING:
            st.step_bid(masters["Neutral"].select_bid(st, rng))

        step_i = 0
        while not st.done:
            acts = st.legal_actions(4)
            if len(acts) == 1:
                st.step_play(acts[0], validate=False)
                step_i += 1
                continue

            # Run Neutral search once to check if state triggers search
            res_n = neutral_eng.search_state(st, acts)
            if res_n.used_search and len(res_n.candidates) >= 3:
                total_searched += 1
                # Evaluate top candidates on EXACT SAME 64 worlds for all 5 styles!
                p = int(st.current_player)
                rel = (p - int(st.landlord) + 4) % 4
                cands = [x[0] for x in res_n.candidates[:5]]
                cand_acts = [acts[idx] for idx in cands]
                priors = {x[0]: x[1] for x in res_n.candidates}

                # Compute raw [K, 64] matrix once using Neutral engine + fixed seed
                s_feat = np.zeros((1,), dtype=np.float32)  # unused, get aux belief via search helper
                from fiend import encode_history_raw, encode_state_feature
                sf_t = torch.from_numpy(encode_state_feature(st)).unsqueeze(0).to(device)
                hr, hl = encode_history_raw(st, 64)
                hr_t = torch.from_numpy(hr).unsqueeze(0).to(device)
                hl_t = torch.tensor([hl], dtype=torch.int32, device=device)
                with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    bh = bundle.actors[rel].encode_backbone(sf_t, hr_t, hl_t)
                    own_t, bomb_t = bundle.actors[rel].predict_aux_belief_full(bh)
                own_p = own_t[0].cpu().numpy()
                bomb_p = bomb_t[0].cpu().numpy()

                # Evaluate per-world win probs [K, 64] cleanly by temporarily patching _aggregate_world_probs
                captured = {}
                orig_agg = neutral_eng._aggregate_world_probs
                def _cap(pkw, ca):
                    captured["pkw"] = pkw.copy()
                    return orig_agg(pkw, ca)
                neutral_eng._aggregate_world_probs = _cap  # type: ignore[method-assign]
                try:
                    neutral_eng._evaluate_worlds_batched(
                        st, cand_acts, own_p, acting_is_ll=(rel == 0),
                        num_worlds_override=64, rollout_depth_override=8,
                        bomb_probs=bomb_p, seed_override=base_seed + g_i * 1000 + step_i,
                    )
                finally:
                    neutral_eng._aggregate_world_probs = orig_agg  # type: ignore[method-assign]

                pkw = captured["pkw"]  # [K, 64]
                picks: Dict[str, int] = {}
                for mname, mag in masters.items():
                    sc = mag.engine._aggregate_world_probs(pkw, cand_acts)
                    comb = np.array(
                        [mag.engine._combine_score(float(sc[k]), priors[cands[k]], 0.0) for k in range(len(cands))]
                    )
                    picks[mname] = int(np.argmax(comb))
                    if picks[mname] != picks["Neutral"]:
                        div_counts[mname] += 1

                if len(set(picks.values())) >= 3:
                    # Record crisp high-divergence showcase
                    means = pkw.mean(axis=1)
                    sp = np.sort(pkw, axis=1)
                    cvars = sp[:, :16].mean(axis=1)
                    tops = sp[:, -16:].mean(axis=1)
                    stds = pkw.std(axis=1)
                    spread = float(stds.max() - stds.min())
                    role = "地主" if rel == 0 else ("下家" if rel == 1 else ("对家" if rel == 2 else "上家"))
                    examples.append((
                        spread,
                        dict(
                            seed=base_seed + g_i * 13,
                            step=step_i + 1,
                            role=role,
                            hand=format_hand(st.hands[p]),
                            rem=[sum(st.hands[q]) for q in range(4)],
                            last=("自由出牌" if st.last_move.is_pass() else format_move(st.last_move)),
                            cands=[
                                (
                                    f"{format_move(cand_acts[k].logic)}({format_hand(cand_acts[k].phys)})"
                                    if not cand_acts[k].logic.is_pass()
                                    else "PASS",
                                    float(priors[cands[k]]),
                                    float(means[k]),
                                    float(cvars[k]),
                                    float(tops[k]),
                                    float(stds[k]),
                                )
                                for k in range(len(cands))
                            ],
                            picks={m: picks[m] for m in names},
                        ),
                    ))

            st.step_play(acts[res_n.best_action_idx], validate=False)
            step_i += 1

    print(f"在 {num_games} 局共 {total_searched} 个触发搜索的焦灼局面中，与【均衡大师(Mean)】选牌分歧率：", flush=True)
    for mname in names[1:]:
        pct = 100.0 * div_counts[mname] / max(1, total_searched)
        print(f"  - {masters[mname].label:16s}: {div_counts[mname]:3d}/{total_searched} ({pct:5.1f}%)", flush=True)

    examples.sort(key=lambda x: -x[0])
    print(f"\n精选 {min(3, len(examples))} 个「三派及以上产生鲜明分歧」的真实局面：", flush=True)
    for idx_e, (_, ex) in enumerate(examples[:3]):
        print(f"\n  [分歧案例 #{idx_e+1}] seed={ex['seed']} 第{ex['step']}手 | {ex['role']} | 桌面={ex['last']} | 四家余牌={ex['rem']}")
        print(f"    己方手牌: {ex['hand']}")
        for k, (astr, pr, mn, cv, tp, sd) in enumerate(ex["cands"]):
            who = [masters[m].label.split("(")[0] for m, pk in ex["picks"].items() if pk == k]
            tag = f"  <== 选中: {', '.join(who)}" if who else ""
            print(f"    候选{k}: {astr:32s} | 先验={pr:.2f} | 均值={mn:.3f} | 最坏25%={cv:.3f} | 最好25%={tp:.3f} | 波动σ={sd:.3f}{tag}")


def run_4master_table(
    masters: Dict[str, SearchTableAgent],
    num_deals: int = 40,
    base_seed: int = 998000,
) -> None:
    """4-seat rotation tournament with 4 Grandmaster search styles at the SAME table."""
    table_names = ["Neutral", "CVaR", "Optimistic", "Tempo"]
    table_agents = [masters[n] for n in table_names]
    labels = {n: masters[n].label for n in table_names}
    stats_map: Dict[str, BehaviorStats] = defaultdict(BehaviorStats)
    rng = np.random.default_rng(base_seed)

    # Track per-deal duplicate scores for each of the 4 styles (each deal rotated 4 times across seats!)
    deal_scores: Dict[str, List[float]] = {n: [] for n in table_names}
    t0 = time.perf_counter()

    print(
        f"\n================ 2. 四大搜索高手同桌 4 座位轮转混战 ({num_deals}副×4轮转={num_deals*4}局) ================",
        flush=True,
    )
    for d in range(num_deals):
        d_seed = base_seed + d * 19 + 3
        fb = int(rng.integers(0, 4))
        acc = {n: 0.0 for n in table_names}
        for rot in range(4):
            rotated = [table_agents[(s + rot) % 4] for s in range(4)]
            rec = play_single_table_game(rotated, seed=d_seed, first_bidder=fb, rng=rng, stats_map=stats_map)
            for s in range(4):
                acc[rotated[s].name] += float(rec["rewards"][s])
        for n in table_names:
            deal_scores[n].append(acc[n] / 4.0)
        if (d + 1) % 10 == 0 or (d + 1) == num_deals:
            el = time.perf_counter() - t0
            parts = " | ".join(f"{n}:{np.mean(deal_scores[n]):+.3f}" for n in table_names)
            print(f"  [{d+1:2d}/{num_deals} deals, {el:5.1f}s] 复式场均净分: {parts}", flush=True)

    print("\n--- 四大师同桌 4 座位轮转复式净分榜（彻底消除发牌运气方差）---")
    for n in sorted(table_names, key=lambda x: -float(np.mean(deal_scores[x]))):
        arr = np.asarray(deal_scores[n], dtype=np.float64)
        m = float(arr.mean())
        ci = 1.96 * float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        bs = stats_map[n]
        print(
            f"  {labels[n]:18s} | 复式净分={m:+.3f} ± {ci:.3f} | "
            f"地主胜率={100.0*bs.ll_wins/max(1,bs.ll_games):4.1f}% ({bs.ll_games}局) | "
            f"农民胜率={100.0*bs.p_wins/max(1,bs.p_games):4.1f}% ({bs.p_games}局)"
        )
    print_behavior_table("四大搜索大师行为差异体检", stats_map, table_names, labels)


def main() -> None:
    p = argparse.ArgumentParser(description="Scheme-B Grandmaster Search Risk/Tempo Styles Showdown")
    p.add_argument("--ckpt", type=str, default="checkpoints/fiend_v3_exit_iter2/latest.pt")
    p.add_argument("--div-games", type=int, default=12)
    p.add_argument("--table-deals", type=int, default=35)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    bundle = load_checkpoint_bundle(args.ckpt, device=device)
    masters = build_search_masters(bundle, device=device, seed=2026)

    run_side_by_side_divergence(bundle, masters, device=device, num_games=args.div_games)
    run_4master_table(masters, num_deals=args.table_deals)


if __name__ == "__main__":
    main()
