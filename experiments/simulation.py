"""Tournament simulation and evaluation benchmarks for Fisk DEL Planner."""

import os
import random
import time
from typing import Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.action_models import apply_epistemic_turn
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
    get_valid_ranks_to_ask,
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


def play_single_game(
    agents: List[BaseAgent],
    initial_model: EpistemicModel,
    initial_state: GameState,
    seed: int = 0,
    max_turns: int = 100,
) -> Dict[str, object]:
    """
    Simulate one complete 4-player simplified Fisk game while maintaining
    the shared EpistemicModel M = (S, pi, K_1..K_4) after every public/semi-private event.
    """
    rng = random.Random(seed)
    state = initial_state
    model = initial_model

    current_player = 0
    turns = 0
    world_counts: List[int] = [len(model.states)]

    while not is_game_over(state) and turns < max_turns:
        # If current player has no cards, draw from pile if possible, else pass turn
        if sum(state[current_player]) == 0:
            drawn = sample_draw_from_pile(state, rng)
            if drawn is not None:
                state = apply_draw(state, current_player, drawn)
                from src.action_models import build_draw_action, product_update

                model = product_update(model, build_draw_action(current_player))
                world_counts.append(len(model.states))
            current_player = (current_player + 1) % NUM_PLAYERS
            turns += 1
            continue

        move = agents[current_player].select_move(model, state)
        if move is None:
            current_player = (current_player + 1) % NUM_PLAYERS
            turns += 1
            continue

        target_idx, rank_idx = move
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
        world_counts.append(len(model.states))
        turns += 1

        # In Fisk, a successful ask grants an immediate bonus turn
        if not transferred:
            current_player = (current_player + 1) % NUM_PLAYERS

    scores = get_scores(state)
    max_books = max(scores.values())
    winners = [p for p, b in scores.items() if b == max_books]

    return {
        "scores": scores,
        "winners": winners,
        "turns": turns,
        "final_worlds": len(model.states),
        "world_trajectory": world_counts,
    }


def run_tournament(
    matchup_name: str,
    agent_factories: List[callable],
    num_games: int = 30,
    base_seed: int = 42,
) -> Dict[str, object]:
    """Run num_games across sampled initial deals and aggregate performance metrics."""
    print(f"\n--- Running Matchup: {matchup_name} ({num_games} games) ---")
    start_time = time.time()

    initial_model = build_initial_epistemic_model()
    all_deals = sorted(generate_initial_deals())
    rng = random.Random(base_seed)
    sampled_deals = rng.sample(all_deals, k=min(num_games, len(all_deals)))

    win_shares = {p: 0.0 for p in range(NUM_PLAYERS)}
    total_books = {p: 0 for p in range(NUM_PLAYERS)}
    turn_lengths: List[int] = []
    final_world_sizes: List[int] = []

    for idx, deal in enumerate(sampled_deals):
        agents = [factory(p) for p, factory in enumerate(agent_factories)]
        init_state = create_initial_game_state(deal)
        result = play_single_game(
            agents=agents,
            initial_model=initial_model,
            initial_state=init_state,
            seed=base_seed + idx,
        )

        scores: Dict[int, int] = result["scores"]  # type: ignore[assignment]
        winners: List[int] = result["winners"]  # type: ignore[assignment]
        for p in range(NUM_PLAYERS):
            total_books[p] += scores[p]
        for w in winners:
            win_shares[w] += 1.0 / len(winners)

        turn_lengths.append(result["turns"])  # type: ignore[arg-type]
        final_world_sizes.append(result["final_worlds"])  # type: ignore[arg-type]

    elapsed = time.time() - start_time
    sample_agents = [factory(p) for p, factory in enumerate(agent_factories)]

    for p in range(NUM_PLAYERS):
        win_rate = (win_shares[p] / num_games) * 100.0
        avg_books = total_books[p] / num_games
        print(
            f"  Player {p} ({sample_agents[p].name:<16}): "
            f"Win Rate = {win_rate:5.1f}% | Avg Books = {avg_books:.2f}"
        )

    print(
        f"  Avg Game Length: {np.mean(turn_lengths):.1f} turns | "
        f"Avg Final Worlds: {np.mean(final_world_sizes):.1f} | "
        f"Time: {elapsed:.2f}s"
    )

    return {
        "matchup": matchup_name,
        "agent_names": [a.name for a in sample_agents],
        "win_rates": [(win_shares[p] / num_games) * 100.0 for p in range(NUM_PLAYERS)],
        "avg_books": [total_books[p] / num_games for p in range(NUM_PLAYERS)],
        "avg_turns": float(np.mean(turn_lengths)),
    }


def save_results_plot(results: List[Dict[str, object]], output_path: str) -> None:
    """Generate a side-by-side bar chart comparing win rates across matchups."""
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4.5), sharey=True)
    if len(results) == 1:
        axes = [axes]

    colors = ["#2b5c8f", "#7a9eb1", "#a3b8c2", "#c7d3d9"]

    for ax, res in zip(axes, results):
        names = res["agent_names"]
        win_rates = res["win_rates"]
        bars = ax.bar(names, win_rates, color=colors)
        ax.set_title(res["matchup"], fontsize=11, fontweight="bold")
        ax.set_ylabel("Win Rate (%)")
        ax.set_ylim(0, 75)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for bar, rate in zip(bars, win_rates):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{rate:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200)
    print(f"\nSaved benchmark plot to {output_path}")


if __name__ == "__main__":
    # Matchup 1: 1 Epistemic Agent (depth 1) vs 3 Random Agents
    res_vs_random = run_tournament(
        matchup_name="Epistemic (P0) vs 3 Random",
        agent_factories=[
            lambda p: EpistemicAgent(p, depth=1),
            lambda p: RandomAgent(p, seed=100 + p),
            lambda p: RandomAgent(p, seed=200 + p),
            lambda p: RandomAgent(p, seed=300 + p),
        ],
        num_games=30,
        base_seed=42,
    )

    # Matchup 2: 1 Epistemic Agent (depth 1) vs 3 Heuristic Agents
    res_vs_heuristic = run_tournament(
        matchup_name="Epistemic (P0) vs 3 Heuristic",
        agent_factories=[
            lambda p: EpistemicAgent(p, depth=1),
            lambda p: HeuristicAgent(p, seed=100 + p),
            lambda p: HeuristicAgent(p, seed=200 + p),
            lambda p: HeuristicAgent(p, seed=300 + p),
        ],
        num_games=30,
        base_seed=42,
    )

    save_results_plot([res_vs_random, res_vs_heuristic], "experiments/results.png")