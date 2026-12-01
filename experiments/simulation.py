"""Comprehensive tournament simulation and DEL analysis benchmarks for Fisk DEL Planner."""

import json
import math
import os
import random
import time
from typing import Callable, Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.action_models import (
    apply_epistemic_turn,
    build_draw_action,
    product_update,
)
from src.agents import BaseAgent, EpistemicAgent, HeuristicAgent, RandomAgent
from src.epistemic_model import EpistemicModel, build_initial_epistemic_model
from src.game_engine import (
    GameState,
    NUM_PLAYERS,
    NUM_RANKS,
    apply_ask,
    apply_draw,
    create_initial_game_state,
    generate_initial_deals,
    get_scores,
    is_game_over,
)


def sample_draw_from_pile(state: GameState, rng: random.Random) -> Optional[int]:
    """Randomly sample a rank index from the remaining pile weighted by card counts."""
    pile = state[4]
    available_cards: List[int] = []
    for r in range(NUM_RANKS):
        available_cards.extend([r] * pile[r])
    if not available_cards:
        return None
    return rng.choice(available_cards)


def _draw_if_hand_empty(
    state: GameState,
    model: EpistemicModel,
    player_idx: int,
    rng: random.Random,
) -> Tuple[GameState, EpistemicModel, bool]:
    """
    Paper rule: If player_idx has an empty hand (at start of turn OR after laying down a book),
    draw 1 card from the pile if non-empty and update the epistemic model.
    Returns (new_state, new_model, did_draw).
    """
    if sum(state[player_idx]) == 0 and sum(state[4]) > 0:
        drawn = sample_draw_from_pile(state, rng)
        if drawn is not None:
            new_state = apply_draw(state, player_idx, drawn)
            new_model = product_update(model, build_draw_action(player_idx))
            return new_state, new_model, True
    return state, model, False


def play_single_game(
    agents: List[BaseAgent],
    initial_model: EpistemicModel,
    initial_state: GameState,
    seed: int = 0,
    max_turns: int = 100,
) -> Dict[str, object]:
    """
    Simulate one complete 4-player simplified Fisk game under exact paper rules:
    1. Empty hand at start of turn -> draw 1 card from pile, THEN continue to ask.
    2. Hand emptied mid-turn by laying down a book -> draw 1 card from pile, keep asking.
    3. Tracks:
       - World trajectory |S_t| and each player's |K_i(s_t)| over time
       - Move decision times per agent
       - Post-leak book steals (opponent completes a book right after a failed ask leaked a rank)
       - Paper's Queen-inference situation occurrence
       - Whether the 100-turn cap was hit
    """
    rng = random.Random(seed)
    state = initial_state
    model = initial_model

    current_player = 0
    turns = 0
    hit_turn_cap = False

    # Knowledge dynamics trajectories
    total_world_trajectory: List[int] = [len(model.states)]
    player_world_trajectories: Dict[int, List[int]] = {
        p: [len(model.get_possible_states(state, p))] for p in range(NUM_PLAYERS)
    }

    # Timing per agent
    move_times_ms: Dict[int, List[float]] = {p: [] for p in range(NUM_PLAYERS)}

    # Higher-order reasoning metrics
    failed_asks_count = 0
    post_leak_book_steals = 0
    # Tracks active leaked info: (leaker_id, leaked_rank) -> set of opponents who now know leaker holds rank
    recent_leaks: List[Tuple[int, int, List[int]]] = []

    # Theory vs. results: paper's worked Queen-inference event
    queen_inference_occurred = False

    while not is_game_over(state):
        if turns >= max_turns:
            hit_turn_cap = True
            break

        # Paper Rule 1: Empty hand at start of turn -> draw, THEN go on to ask
        state, model, drew_at_start = _draw_if_hand_empty(
            state, model, current_player, rng
        )
        if drew_at_start:
            total_world_trajectory.append(len(model.states))
            for p in range(NUM_PLAYERS):
                player_world_trajectories[p].append(
                    len(model.get_possible_states(state, p))
                )

        # If hand is STILL empty (pile is also empty), pass turn
        if sum(state[current_player]) == 0:
            current_player = (current_player + 1) % NUM_PLAYERS
            turns += 1
            continue

        # Measure decision time for current_player
        t0 = time.perf_counter()
        move = agents[current_player].select_move(model, state)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        move_times_ms[current_player].append(dt_ms)

        if move is None:
            current_player = (current_player + 1) % NUM_PLAYERS
            turns += 1
            continue

        target_idx, rank_idx = move
        books_before = state[5]
        drawn_rank = sample_draw_from_pile(state, rng)

        # Execute physical game transition
        next_state, transferred = apply_ask(
            state,
            asker_idx=current_player,
            target_idx=target_idx,
            rank_idx=rank_idx,
            drawn_rank=drawn_rank,
        )

        # Update shared DEL EpistemicModel
        model = apply_epistemic_turn(
            model=model,
            asker_idx=current_player,
            target_idx=target_idx,
            rank_idx=rank_idx,
            cards_transferred=transferred,
        )

        state = next_state
        turns += 1

        # Record post-move knowledge dynamics
        total_world_trajectory.append(len(model.states))
        for p in range(NUM_PLAYERS):
            player_world_trajectories[p].append(
                len(model.get_possible_states(state, p))
            )

        # Check if current_player completed a book by exploiting a prior leak
        if transferred and books_before[rank_idx] is None and state[5][rank_idx] == current_player:
            for leaker_id, leaked_r, informed_opps in recent_leaks:
                if (
                    leaked_r == rank_idx
                    and target_idx == leaker_id
                    and current_player in informed_opps
                ):
                    post_leak_book_steals += 1
                    break

        # If move missed ("Fisk!"), record which opponents now know current_player holds rank_idx
        if not transferred:
            failed_asks_count += 1
            informed_opps = [
                opp
                for opp in range(NUM_PLAYERS)
                if opp != current_player
                and state[opp][rank_idx] > 0
                and model.models(
                    state, ("K", opp, ("atom", "has_at_least", current_player, rank_idx, 1))
                )
            ]
            if informed_opps:
                recent_leaks.append((current_player, rank_idx, informed_opps))

            # Check paper's worked example condition:
            # An observer holds 2 copies of rank_idx and now knows asker holds >=1 and target holds 0
            for obs in range(NUM_PLAYERS):
                if obs not in (current_player, target_idx) and state[obs][rank_idx] == 2:
                    knows_asker = model.models(
                        state, ("K", obs, ("atom", "has_at_least", current_player, rank_idx, 1))
                    )
                    knows_target_zero = model.models(
                        state, ("K", obs, ("atom", "has", target_idx, rank_idx, 0))
                    )
                    if knows_asker and knows_target_zero:
                        queen_inference_occurred = True

        # Paper Rule 2: If hand was emptied by laying down a book, draw and keep asking
        if transferred:
            state, model, drew_after_book = _draw_if_hand_empty(
                state, model, current_player, rng
            )
            if drew_after_book:
                total_world_trajectory.append(len(model.states))
                for p in range(NUM_PLAYERS):
                    player_world_trajectories[p].append(
                        len(model.get_possible_states(state, p))
                    )
        else:
            # Turn passes only on "Fisk!"
            current_player = (current_player + 1) % NUM_PLAYERS

    scores = get_scores(state)
    max_books = max(scores.values())
    winners = [p for p, b in scores.items() if b == max_books]

    return {
        "scores": scores,
        "winners": winners,
        "turns": turns,
        "hit_turn_cap": hit_turn_cap,
        "final_worlds": len(model.states),
        "total_world_trajectory": total_world_trajectory,
        "player_world_trajectories": player_world_trajectories,
        "move_times_ms": move_times_ms,
        "failed_asks": failed_asks_count,
        "post_leak_book_steals": post_leak_book_steals,
        "queen_inference_occurred": queen_inference_occurred,
    }


def _compute_ci95(values: List[float]) -> Tuple[float, float]:
    """Return (mean, 95% confidence interval half-width = 1.96 * SE)."""
    n = len(values)
    if n <= 1:
        return (float(values[0]) if n == 1 else 0.0), 0.0
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))
    ci = 1.96 * (std / math.sqrt(n))
    return mean, ci


def run_tournament(
    matchup_name: str,
    seat_roles: List[Tuple[str, Callable[[int], BaseAgent]]],
    num_games: int = 80,
    rotate_seats: bool = True,
    base_seed: int = 42,
) -> Dict[str, object]:
    """
    Run `num_games` with optional seat rotation across all 4 positions so going first (P0)
    does not skew results. Reports win rates with 95% confidence intervals, move times,
    post-leak book steals, turn-cap hits, and paper example occurrences.
    """
    print(f"\n=== Matchup: {matchup_name} (N={num_games}, rotate_seats={rotate_seats}) ===")
    t_start = time.time()

    initial_model = build_initial_epistemic_model()
    all_deals = sorted(generate_initial_deals())
    rng = random.Random(base_seed)
    sampled_deals = rng.sample(all_deals, k=min(num_games, len(all_deals)))

    role_names = [r[0] for r in seat_roles]
    # Per-game win share and books per role index (0..3)
    role_win_history: Dict[int, List[float]] = {r: [] for r in range(NUM_PLAYERS)}
    role_book_history: Dict[int, List[float]] = {r: [] for r in range(NUM_PLAYERS)}
    role_move_times: Dict[int, List[float]] = {r: [] for r in range(NUM_PLAYERS)}

    turn_lengths: List[int] = []
    cap_hits = 0
    total_failed_asks = 0
    total_leak_steals = 0
    queen_inference_games = 0
    sample_trajectories: Optional[Dict[str, object]] = None

    for idx, deal in enumerate(sampled_deals):
        shift = (idx % NUM_PLAYERS) if rotate_seats else 0
        # Rotate which role sits in seat p
        agents: List[BaseAgent] = []
        seat_to_role: Dict[int, int] = {}
        for seat in range(NUM_PLAYERS):
            role_idx = (seat - shift) % NUM_PLAYERS
            seat_to_role[seat] = role_idx
            agents.append(seat_roles[role_idx][1](seat))

        init_state = create_initial_game_state(deal)
        res = play_single_game(
            agents=agents,
            initial_model=initial_model,
            initial_state=init_state,
            seed=base_seed + idx,
        )

        if idx == 0:
            sample_trajectories = {
                "total_worlds": res["total_world_trajectory"],
                "player_worlds": res["player_world_trajectories"],
                "seat_labels": [role_names[seat_to_role[s]] for s in range(NUM_PLAYERS)],
            }

        scores: Dict[int, int] = res["scores"]  # type: ignore[assignment]
        winners: List[int] = res["winners"]  # type: ignore[assignment]
        move_times: Dict[int, List[float]] = res["move_times_ms"]  # type: ignore[assignment]

        for seat in range(NUM_PLAYERS):
            r_idx = seat_to_role[seat]
            win_share = (1.0 / len(winners)) if seat in winners else 0.0
            role_win_history[r_idx].append(win_share * 100.0)
            role_book_history[r_idx].append(float(scores[seat]))
            role_move_times[r_idx].extend(move_times[seat])

        turn_lengths.append(res["turns"])  # type: ignore[arg-type]
        if res["hit_turn_cap"]:
            cap_hits += 1
        total_failed_asks += res["failed_asks"]  # type: ignore[arg-type]
        total_leak_steals += res["post_leak_book_steals"]  # type: ignore[arg-type]
        if res["queen_inference_occurred"]:
            queen_inference_games += 1

    elapsed = time.time() - t_start
    summary_roles: List[Dict[str, object]] = []

    for r_idx in range(NUM_PLAYERS):
        win_mean, win_ci = _compute_ci95(role_win_history[r_idx])
        book_mean, book_ci = _compute_ci95(role_book_history[r_idx])
        avg_ms = float(np.mean(role_move_times[r_idx])) if role_move_times[r_idx] else 0.0
        print(
            f"  Role {r_idx} ({role_names[r_idx]:<22}): "
            f"Win = {win_mean:5.1f}% ± {win_ci:4.1f}% | "
            f"Books = {book_mean:.2f} ± {book_ci:.2f} | "
            f"Time/move = {avg_ms:6.2f} ms"
        )
        summary_roles.append(
            {
                "role": role_names[r_idx],
                "win_rate": win_mean,
                "win_ci95": win_ci,
                "avg_books": book_mean,
                "books_ci95": book_ci,
                "avg_move_ms": avg_ms,
            }
        )

    leak_steal_pct = (
        (total_leak_steals / total_failed_asks) * 100.0 if total_failed_asks > 0 else 0.0
    )
    queen_pct = (queen_inference_games / num_games) * 100.0
    print(
        f"  Avg Turns: {np.mean(turn_lengths):.1f} | "
        f"100-Turn Cap Hits: {cap_hits}/{num_games} | "
        f"Post-Leak Book Steals: {total_leak_steals}/{total_failed_asks} ({leak_steal_pct:.1f}%) | "
        f"Queen-Inference Games: {queen_inference_games}/{num_games} ({queen_pct:.1f}%) | "
        f"Total Time: {elapsed:.1f}s"
    )

    return {
        "matchup": matchup_name,
        "num_games": num_games,
        "rotate_seats": rotate_seats,
        "roles": summary_roles,
        "avg_turns": float(np.mean(turn_lengths)),
        "turn_cap_hits": cap_hits,
        "failed_asks": total_failed_asks,
        "post_leak_book_steals": total_leak_steals,
        "post_leak_steal_rate": leak_steal_pct,
        "queen_inference_games": queen_inference_games,
        "queen_inference_rate": queen_pct,
        "sample_trajectories": sample_trajectories,
    }


def save_all_plots(results: List[Dict[str, object]], output_dir: str = "experiments") -> None:
    """
    Generate:
    1. `experiments/results.png`: Win rates with 95% CI error bars across all paper match-ups.
    2. `experiments/knowledge_dynamics.png`: Total worlds |S_t| and per-player |K_i(s_t)| over a game.
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- Plot 1: Win Rates with 95% Confidence Intervals ---
    n_panels = len(results)
    cols = 3
    rows = math.ceil(n_panels / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.3 * rows), sharey=True)
    axes_flat = np.array(axes).flatten()

    colors = ["#1f4e78", "#5b9bd5", "#8faadc", "#bfbfbf"]

    for idx, res in enumerate(results):
        ax = axes_flat[idx]
        roles = res["roles"]  # type: ignore[assignment]
        names = [r["role"] for r in roles]
        win_rates = [r["win_rate"] for r in roles]
        cis = [r["win_ci95"] for r in roles]

        bars = ax.bar(
            range(len(names)),
            win_rates,
            yerr=cis,
            capsize=4,
            color=colors[: len(names)],
            edgecolor="black",
            linewidth=0.6,
        )
        ax.axhline(25.0, color="red", linestyle=":", linewidth=1.0, label="25% Random")
        ax.set_title(res["matchup"], fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
        if idx % cols == 0:
            ax.set_ylabel("Win Rate (%) ± 95% CI")
        ax.set_ylim(0, 75)
        ax.grid(axis="y", linestyle="--", alpha=0.45)

        for bar, rate, ci in zip(bars, win_rates, cis):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ci + 1.5,
                f"{rate:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for j in range(n_panels, len(axes_flat)):
        axes_flat[j].axis("off")

    plt.tight_layout()
    results_path = os.path.join(output_dir, "results.png")
    plt.savefig(results_path, dpi=220)
    plt.close(fig)
    print(f"\nSaved tournament results plot to {results_path}")

    # --- Plot 2: Knowledge Dynamics Trajectory ---
    traj_data = results[0].get("sample_trajectories")
    if traj_data:
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        total_w = traj_data["total_worlds"]  # type: ignore[index]
        steps = list(range(len(total_w)))

        ax1.plot(steps, total_w, marker="o", linewidth=2, color="#1f4e78")
        ax1.set_yscale("log")
        ax1.set_title("Global Epistemic State Space |S_t| (Log Scale)", fontweight="bold")
        ax1.set_xlabel("Event Step t")
        ax1.set_ylabel("Possible Worlds |S_t|")
        ax1.grid(True, linestyle="--", alpha=0.5)

        player_w = traj_data["player_worlds"]  # type: ignore[index]
        seat_labels = traj_data["seat_labels"]  # type: ignore[index]
        for p in range(NUM_PLAYERS):
            ax2.plot(
                steps,
                player_w[p],
                marker=".",
                linewidth=1.6,
                label=f"Seat {p} ({seat_labels[p]})",
            )
        ax2.set_yscale("log")
        ax2.set_title("Individual Uncertainty |[s_t]_{K_i}| Over Time", fontweight="bold")
        ax2.set_xlabel("Event Step t")
        ax2.set_ylabel("Player Equivalence Class Size")
        ax2.legend(fontsize=8)
        ax2.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        kd_path = os.path.join(output_dir, "knowledge_dynamics.png")
        plt.savefig(kd_path, dpi=220)
        plt.close(fig2)
        print(f"Saved knowledge dynamics plot to {kd_path}")


if __name__ == "__main__":
    NUM_GAMES = 80  # 20 games per rotated seat across all 4 seats

    # 1. Epistemic (d=1, lp=2.0) vs 3 Random (with seat rotation)
    res_vs_random = run_tournament(
        matchup_name="1. Epistemic (d=1) vs 3 Random",
        seat_roles=[
            ("Epistemic_d1_lp2", lambda p: EpistemicAgent(p, depth=1, leak_penalty=2.0)),
            ("Random_1", lambda p: RandomAgent(p, seed=100 + p)),
            ("Random_2", lambda p: RandomAgent(p, seed=200 + p)),
            ("Random_3", lambda p: RandomAgent(p, seed=300 + p)),
        ],
        num_games=NUM_GAMES,
        rotate_seats=True,
        base_seed=42,
    )

    # 2. Epistemic (d=1, lp=2.0) vs 3 Heuristic (with seat rotation)
    res_vs_heuristic = run_tournament(
        matchup_name="2. Epistemic (d=1) vs 3 Heuristic",
        seat_roles=[
            ("Epistemic_d1_lp2", lambda p: EpistemicAgent(p, depth=1, leak_penalty=2.0)),
            ("Heuristic_1", lambda p: HeuristicAgent(p, seed=100 + p)),
            ("Heuristic_2", lambda p: HeuristicAgent(p, seed=200 + p)),
            ("Heuristic_3", lambda p: HeuristicAgent(p, seed=300 + p)),
        ],
        num_games=NUM_GAMES,
        rotate_seats=True,
        base_seed=42,
    )

    # 3. Higher-order reasoning ablation: Epistemic WITHOUT leak penalty (lp=0.0) vs 3 Heuristic
    res_no_penalty = run_tournament(
        matchup_name="3. Epistemic (lp=0) vs 3 Heuristic",
        seat_roles=[
            ("Epistemic_d1_lp0", lambda p: EpistemicAgent(p, depth=1, leak_penalty=0.0)),
            ("Heuristic_1", lambda p: HeuristicAgent(p, seed=100 + p)),
            ("Heuristic_2", lambda p: HeuristicAgent(p, seed=200 + p)),
            ("Heuristic_3", lambda p: HeuristicAgent(p, seed=300 + p)),
        ],
        num_games=NUM_GAMES,
        rotate_seats=True,
        base_seed=42,
    )

    # 4. Depth-2 Lookahead vs 3 Heuristic (tractability & performance comparison)
    res_depth2 = run_tournament(
        matchup_name="4. Epistemic (d=2) vs 3 Heuristic",
        seat_roles=[
            ("Epistemic_d2_lp2", lambda p: EpistemicAgent(p, depth=2, leak_penalty=2.0)),
            ("Heuristic_1", lambda p: HeuristicAgent(p, seed=100 + p)),
            ("Heuristic_2", lambda p: HeuristicAgent(p, seed=200 + p)),
            ("Heuristic_3", lambda p: HeuristicAgent(p, seed=300 + p)),
        ],
        num_games=NUM_GAMES,
        rotate_seats=True,
        base_seed=42,
    )

    # 5. Mixed Table: Epistemic (d=2), Epistemic (d=1), Heuristic, Random
    res_mixed = run_tournament(
        matchup_name="5. Mixed Table (d2, d1, Heur, Rand)",
        seat_roles=[
            ("Epistemic_d2_lp2", lambda p: EpistemicAgent(p, depth=2, leak_penalty=2.0)),
            ("Epistemic_d1_lp2", lambda p: EpistemicAgent(p, depth=1, leak_penalty=2.0)),
            ("Heuristic", lambda p: HeuristicAgent(p, seed=100 + p)),
            ("Random", lambda p: RandomAgent(p, seed=200 + p)),
        ],
        num_games=NUM_GAMES,
        rotate_seats=True,
        base_seed=42,
    )

    # 6. Epistemic vs Epistemic (4-way mirror match)
    res_mirror = run_tournament(
        matchup_name="6. Epistemic vs Epistemic (4-Way)",
        seat_roles=[
            ("Epistemic_A", lambda p: EpistemicAgent(p, depth=1, leak_penalty=2.0)),
            ("Epistemic_B", lambda p: EpistemicAgent(p, depth=1, leak_penalty=2.0)),
            ("Epistemic_C", lambda p: EpistemicAgent(p, depth=1, leak_penalty=2.0)),
            ("Epistemic_D", lambda p: EpistemicAgent(p, depth=1, leak_penalty=2.0)),
        ],
        num_games=40,
        rotate_seats=False,
        base_seed=42,
    )

    all_results = [
        res_vs_random,
        res_vs_heuristic,
        res_no_penalty,
        res_depth2,
        res_mixed,
        res_mirror,
    ]

    with open("experiments/results_data.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved full experimental data to experiments/results_data.json")

    save_all_plots(all_results, output_dir="experiments")