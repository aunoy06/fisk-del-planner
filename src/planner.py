"""Epistemic planning via bounded lookahead search and higher-order knowledge evaluation."""

from typing import Dict, List, Optional, Tuple
from src.action_models import apply_epistemic_turn
from src.epistemic_model import (
    EpistemicModel,
    ObservationSignature,
    get_observation_signature,
)
from src.game_engine import (
    GameState,
    NUM_PLAYERS,
    NUM_RANKS,
    apply_ask,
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
    if not non_empty_opponents:
        non_empty_opponents = [p for p in range(NUM_PLAYERS) if p != agent_id]

    return [(target, rank) for target in non_empty_opponents for rank in valid_ranks]


def evaluate_epistemic_state(
    model: EpistemicModel,
    actual_state: GameState,
    agent_id: int,
    leak_penalty: float = 2.0,
) -> float:
    """
    Heuristic utility of an epistemic state from agent_id's perspective:
    + Rewards completed books owned by agent_id (+10.0 per book)
    - Penalizes books owned by opponents (-8.0 per book)
    + Rewards holding pairs (2 copies of a rank, +2.5) and singles (+0.5)
    + Rewards certainty: knowing an opponent holds a rank we also hold (+1.5)
    - Penalizes information leaks: an opponent knowing we hold a rank they also hold (-leak_penalty)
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

        for opp in range(NUM_PLAYERS):
            if opp == agent_id:
                continue

            worlds_opp_has_r = sum(1 for w in possible_worlds if w[opp][r] > 0)
            prob_opp_has_r = worlds_opp_has_r / total_worlds

            if prob_opp_has_r >= 0.75:
                score += 1.5 * prob_opp_has_r

            if leak_penalty > 0.0 and worlds_opp_has_r > 0:
                leak_worlds = sum(
                    1
                    for w in possible_worlds
                    if w[opp][r] > 0
                    and model.models(
                        w, ("K", opp, ("atom", "has_at_least", agent_id, r, 1))
                    )
                )
                leak_ratio = leak_worlds / total_worlds
                score -= leak_penalty * leak_ratio

    return score


def _evaluate_model_expectation(
    next_model: EpistemicModel,
    candidate_states: List[GameState],
    agent_id: int,
    depth: int,
    leak_penalty: float,
    simulate_opponent_reply: bool,
    is_bonus_turn: bool,
) -> float:
    """
    Average value over ALL candidate worlds in `candidate_states` (no single-world sampling).
    Groups states by agent_id's observation signature so states within the same [s]_{K_i}
    equivalence class share their computed value.
    """
    if not candidate_states:
        return -100.0

    sig_buckets: Dict[ObservationSignature, List[GameState]] = {}
    for s in candidate_states:
        sig = get_observation_signature(s, agent_id)
        sig_buckets.setdefault(sig, []).append(s)

    total_states = len(candidate_states)
    expected_val = 0.0

    for sig, group in sig_buckets.items():
        weight = len(group) / total_states
        rep_in_class = group[0]

        # If depth > 1 and agent earned a bonus turn (hit), look ahead one more own move
        if depth > 1 and is_bonus_turn and get_legal_moves(rep_in_class, agent_id):
            _, best_followup_val = _best_move_and_value(
                next_model,
                rep_in_class,
                agent_id,
                depth=depth - 1,
                leak_penalty=leak_penalty,
                simulate_opponent_reply=False,
            )
            class_val = best_followup_val
        elif simulate_opponent_reply and not is_bonus_turn:
            class_val = _simulate_next_opponent_turn(
                next_model, group, agent_id, leak_penalty
            )
        else:
            class_val = evaluate_epistemic_state(
                next_model, rep_in_class, agent_id, leak_penalty=leak_penalty
            )

        expected_val += weight * class_val

    return expected_val


def _successor_worlds(
    source_worlds: List[GameState],
    next_model: EpistemicModel,
    agent_id: int,
    target_idx: int,
    rank_idx: int,
) -> List[GameState]:
    """
    Worlds agent_id considers possible after asking target_idx for rank_idx:
    the image of agent_id's own possible worlds under the move (every possible
    draw on a 'Fisk!'). Restricting to these, rather than filtering next_model,
    keeps out worlds where agent_id's own hand differs from what it knows.
    """
    successors: set = set()
    for w in source_worlds:
        if w[target_idx][rank_idx] > 0 or sum(w[4]) == 0:
            successors.add(apply_ask(w, agent_id, target_idx, rank_idx)[0])
        else:
            for drawn in range(NUM_RANKS):
                if w[4][drawn] > 0:
                    successors.add(
                        apply_ask(w, agent_id, target_idx, rank_idx, drawn_rank=drawn)[0]
                    )
    return sorted(s for s in successors if s in next_model.states)


def _simulate_next_opponent_turn(
    model: EpistemicModel,
    equivalence_class_states: List[GameState],
    agent_id: int,
    leak_penalty: float,
) -> float:
    """
    Optional opponent-response model: simulates the immediate next player (agent_id + 1) % 4
    picking their highest-probability move (e.g., stealing a rank they learned agent_id holds).
    """
    next_opp = (agent_id + 1) % NUM_PLAYERS
    total = len(equivalence_class_states)
    accumulated = 0.0

    for s in equivalence_class_states:
        opp_moves = get_legal_moves(s, next_opp)
        if not opp_moves:
            accumulated += evaluate_epistemic_state(model, s, agent_id, leak_penalty)
            continue

        opp_worlds = model.get_possible_states(s, next_opp)
        best_opp_move = max(
            opp_moves,
            key=lambda m: sum(1 for w in opp_worlds if w[m[0]][m[1]] > 0) / len(opp_worlds),
        )
        t_idx, r_idx = best_opp_move
        hit = s[t_idx][r_idx] > 0
        m_after_opp = apply_epistemic_turn(model, next_opp, t_idx, r_idx, hit)

        # Match resulting state in m_after_opp
        matching = [
            st
            for st in m_after_opp.states
            if st[agent_id][r_idx] == (0 if (hit and t_idx == agent_id) else s[agent_id][r_idx])
        ]
        rep = matching[0] if matching else next(iter(m_after_opp.states))
        accumulated += evaluate_epistemic_state(m_after_opp, rep, agent_id, leak_penalty)

    return accumulated / total


def _best_move_and_value(
    model: EpistemicModel,
    actual_state: GameState,
    agent_id: int,
    depth: int,
    leak_penalty: float,
    simulate_opponent_reply: bool,
) -> Tuple[Optional[Move], float]:
    """Internal helper returning both the optimal Move and its expected value."""
    legal_moves = get_legal_moves(actual_state, agent_id)
    if not legal_moves:
        return None, evaluate_epistemic_state(model, actual_state, agent_id, leak_penalty)

    possible_worlds = model.get_possible_states(actual_state, agent_id)
    total_worlds = len(possible_worlds)

    best_move: Optional[Move] = None
    best_value = float("-inf")

    for target_idx, rank_idx in legal_moves:
        hit_worlds = [w for w in possible_worlds if w[target_idx][rank_idx] > 0]
        p_hit = len(hit_worlds) / total_worlds
        p_miss = 1.0 - p_hit

        expected_value = 0.0

        # Branch 1: Target has the rank (cards transfer + bonus turn)
        if p_hit > 0.0:
            m_hit = apply_epistemic_turn(
                model, agent_id, target_idx, rank_idx, cards_transferred=True
            )
            hit_candidates = _successor_worlds(
                hit_worlds, m_hit, agent_id, target_idx, rank_idx
            )
            val_hit = _evaluate_model_expectation(
                next_model=m_hit,
                candidate_states=hit_candidates,
                agent_id=agent_id,
                depth=depth,
                leak_penalty=leak_penalty,
                simulate_opponent_reply=simulate_opponent_reply,
                is_bonus_turn=True,
            )
            expected_value += p_hit * val_hit

        # Branch 2: Target says "Fisk!" (public leak of rank_idx + semi-private draw)
        if p_miss > 0.0:
            m_miss = apply_epistemic_turn(
                model, agent_id, target_idx, rank_idx, cards_transferred=False
            )
            miss_worlds = [w for w in possible_worlds if w[target_idx][rank_idx] == 0]
            miss_candidates = _successor_worlds(
                miss_worlds, m_miss, agent_id, target_idx, rank_idx
            )
            val_miss = _evaluate_model_expectation(
                next_model=m_miss,
                candidate_states=miss_candidates,
                agent_id=agent_id,
                depth=depth,
                leak_penalty=leak_penalty,
                simulate_opponent_reply=simulate_opponent_reply,
                is_bonus_turn=False,
            )
            expected_value += p_miss * val_miss

        if expected_value > best_value:
            best_value = expected_value
            best_move = (target_idx, rank_idx)

    return best_move, best_value


def choose_best_move(
    model: EpistemicModel,
    actual_state: GameState,
    agent_id: int,
    depth: int = 1,
    leak_penalty: float = 2.0,
    simulate_opponent_reply: bool = False,
) -> Optional[Move]:
    """
    Bounded-horizon epistemic planner:
    Evaluates each legal move (target, rank) across ALL surviving epistemic worlds.
    """
    move, _ = _best_move_and_value(
        model=model,
        actual_state=actual_state,
        agent_id=agent_id,
        depth=depth,
        leak_penalty=leak_penalty,
        simulate_opponent_reply=simulate_opponent_reply,
    )
    return move