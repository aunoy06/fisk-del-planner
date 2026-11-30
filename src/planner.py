"""Epistemic planning via bounded lookahead search and higher-order knowledge evaluation."""

from typing import Dict, List, Optional, Tuple
from src.action_models import apply_epistemic_turn
from src.epistemic_model import EpistemicModel
from src.game_engine import (
    CARDS_PER_RANK,
    GameState,
    NUM_PLAYERS,
    NUM_RANKS,
    get_valid_ranks_to_ask,
)

Move = Tuple[int, int]  # (target_player_idx, rank_idx)


def get_legal_moves(state: GameState, agent_id: int) -> List[Move]:
    """
    Return all legal (target_idx, rank_idx) moves for agent_id.
    An agent can only ask for ranks it holds, and only targets opponents with >= 1 card.
    """
    valid_ranks = get_valid_ranks_to_ask(state, agent_id)
    if not valid_ranks:
        return []

    non_empty_opponents = [
        p for p in range(NUM_PLAYERS) if p != agent_id and sum(state[p]) > 0
    ]
    # If all opponents have empty hands, fallback to any opponent
    if not non_empty_opponents:
        non_empty_opponents = [p for p in range(NUM_PLAYERS) if p != agent_id]

    return [(target, rank) for target in non_empty_opponents for rank in valid_ranks]


def evaluate_epistemic_state(
    model: EpistemicModel, actual_state: GameState, agent_id: int
) -> float:
    """
    Heuristic utility of an epistemic state from agent_id's perspective:
    + Rewards completed books owned by agent_id (+10.0 per book)
    - Penalizes books owned by opponents (-8.0 per book)
    + Rewards holding pairs (2 copies of a rank, +2.5) and singles (+0.5)
    + Rewards certainty: knowing an opponent holds a rank we also hold (+1.5)
    - Penalizes information leaks: an opponent knowing we hold a rank they also hold (-2.0)
    """
    possible_worlds = model.get_possible_states(actual_state, agent_id)
    if not possible_worlds:
        return -100.0

    # 1. Public book score differential (common knowledge across all possible worlds)
    books = actual_state[5]
    own_books = sum(1 for owner in books if owner == agent_id)
    opp_books = sum(1 for owner in books if owner is not None and owner != agent_id)
    score = (10.0 * own_books) - (8.0 * opp_books)

    # 2. Hand structure value (agent_id knows its own hand across all worlds in K_i)
    own_hand = actual_state[agent_id]
    for r in range(NUM_RANKS):
        if own_hand[r] == 2:
            score += 2.5
        elif own_hand[r] == 1:
            score += 0.5

    # 3. Higher-order epistemic reasoning over K_i
    total_worlds = len(possible_worlds)
    for r in range(NUM_RANKS):
        if own_hand[r] == 0:
            continue

        # Check expected probability that opponents hold rank r
        for opp in range(NUM_PLAYERS):
            if opp == agent_id:
                continue

            worlds_opp_has_r = sum(1 for w in possible_worlds if w[opp][r] > 0)
            prob_opp_has_r = worlds_opp_has_r / total_worlds

            # Positive epistemic value if we are confident opp holds rank r
            if prob_opp_has_r >= 0.75:
                score += 1.5 * prob_opp_has_r

            # Epistemic leak penalty: in worlds where opp holds r, does opp KNOW we hold r?
            if worlds_opp_has_r > 0:
                leak_worlds = sum(
                    1
                    for w in possible_worlds
                    if w[opp][r] > 0
                    and model.models(
                        w, ("K", opp, ("atom", "has_at_least", agent_id, r, 1))
                    )
                )
                leak_ratio = leak_worlds / total_worlds
                score -= 2.0 * leak_ratio

    return score


def choose_best_move(
    model: EpistemicModel,
    actual_state: GameState,
    agent_id: int,
    depth: int = 1,
) -> Optional[Move]:
    """
    Bounded-horizon epistemic planner:
    Evaluates each legal move (target, rank) by branching on whether target holds rank
    according to agent_id's current epistemic equivalence class [actual_state]_{K_i}.
    """
    legal_moves = get_legal_moves(actual_state, agent_id)
    if not legal_moves:
        return None
    if len(legal_moves) == 1:
        return legal_moves[0]

    possible_worlds = model.get_possible_states(actual_state, agent_id)
    total_worlds = len(possible_worlds)

    best_move: Optional[Move] = None
    best_value = float("-inf")

    for target_idx, rank_idx in legal_moves:
        # Compute subjective probability that target_idx holds >= 1 copy of rank_idx
        hit_worlds = [w for w in possible_worlds if w[target_idx][rank_idx] > 0]
        p_hit = len(hit_worlds) / total_worlds
        p_miss = 1.0 - p_hit

        expected_value = 0.0

        # Branch 1: Target has the rank (cards transfer + agent gets another turn)
        if p_hit > 0.0:
            m_hit = apply_epistemic_turn(
                model, agent_id, target_idx, rank_idx, cards_transferred=True
            )
            # Representative post-transfer state from hit_worlds
            rep_hit = next(
                s
                for s in m_hit.states
                if s[agent_id][rank_idx] > actual_state[agent_id][rank_idx]
                or s[5][rank_idx] == agent_id
            )
            if depth > 1 and get_legal_moves(rep_hit, agent_id):
                # Bonus turn lookahead
                follow_move = choose_best_move(m_hit, rep_hit, agent_id, depth=depth - 1)
                if follow_move is not None:
                    val_hit = _evaluate_single_step(m_hit, rep_hit, agent_id, follow_move)
                else:
                    val_hit = evaluate_epistemic_state(m_hit, rep_hit, agent_id)
            else:
                val_hit = evaluate_epistemic_state(m_hit, rep_hit, agent_id)
            expected_value += p_hit * val_hit

        # Branch 2: Target says "Fisk!" (public leak of rank_idx + semi-private draw)
        if p_miss > 0.0:
            m_miss = apply_epistemic_turn(
                model, agent_id, target_idx, rank_idx, cards_transferred=False
            )
            # Pick a representative post-draw state consistent with agent_id's hand
            rep_miss = next(
                (
                    s
                    for s in m_miss.states
                    if all(s[agent_id][r] >= actual_state[agent_id][r] for r in range(NUM_RANKS))
                    or any(s[5][r] == agent_id for r in range(NUM_RANKS))
                ),
                next(iter(m_miss.states)),
            )
            val_miss = evaluate_epistemic_state(m_miss, rep_miss, agent_id)
            expected_value += p_miss * val_miss

        if expected_value > best_value:
            best_value = expected_value
            best_move = (target_idx, rank_idx)

    return best_move


def _evaluate_single_step(
    model: EpistemicModel, actual_state: GameState, agent_id: int, move: Move
) -> float:
    """Helper for depth-2 bonus-turn evaluation without deep recursion."""
    target_idx, rank_idx = move
    possible_worlds = model.get_possible_states(actual_state, agent_id)
    total_worlds = len(possible_worlds)
    p_hit = sum(1 for w in possible_worlds if w[target_idx][rank_idx] > 0) / total_worlds
    p_miss = 1.0 - p_hit

    val = 0.0
    if p_hit > 0.0:
        m_hit = apply_epistemic_turn(model, agent_id, target_idx, rank_idx, True)
        rep_hit = next(iter(m_hit.states))
        val += p_hit * evaluate_epistemic_state(m_hit, rep_hit, agent_id)
    if p_miss > 0.0:
        m_miss = apply_epistemic_turn(model, agent_id, target_idx, rank_idx, False)
        rep_miss = next(iter(m_miss.states))
        val += p_miss * evaluate_epistemic_state(m_miss, rep_miss, agent_id)
    return val