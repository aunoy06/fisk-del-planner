"""Tests that the planner reasons only over worlds the agent considers possible."""

import pytest
from src.action_models import apply_epistemic_turn
from src.epistemic_model import EpistemicModel, build_initial_epistemic_model
from src.planner import _successor_worlds, choose_best_move

AGENT, RANK_A = 0, 0
HAND_AK = (1, 1, 0, 0)


@pytest.fixture(scope="module")
def initial_model() -> EpistemicModel:
    return build_initial_epistemic_model()


@pytest.fixture(scope="module")
def actual_state(initial_model):
    return next(s for s in sorted(initial_model.states) if s[AGENT] == HAND_AK)


@pytest.mark.parametrize("target", [1, 2, 3])
@pytest.mark.parametrize("hit", [True, False])
def test_successors_keep_agents_own_hand(initial_model, actual_state, target, hit):
    """After asking for A, the agent's hand must follow from {A, K}, never another hand."""
    possible = initial_model.get_possible_states(actual_state, AGENT)
    source = [w for w in possible if (w[target][RANK_A] > 0) == hit]
    next_model = apply_epistemic_turn(initial_model, AGENT, target, RANK_A, hit)
    successors = _successor_worlds(source, next_model, AGENT, target, RANK_A)

    assert successors
    for s in successors:
        assert s in next_model.states
        hand = s[AGENT]
        if hit:
            # Gained 1 or 2 aces (or laid the A book); K count unchanged.
            assert hand[1] == 1
            assert hand[RANK_A] in (2, 3) or s[5][RANK_A] == AGENT
        else:
            # Still holds A and K, plus exactly one drawn card.
            assert hand[RANK_A] >= 1 and hand[1] >= 1
            assert sum(hand) == 3


def test_hit_successors_exclude_other_hands(initial_model, actual_state):
    """Regression: the old filter averaged over 651 worlds, 463 with the wrong own hand."""
    possible = initial_model.get_possible_states(actual_state, AGENT)
    hit_worlds = [w for w in possible if w[2][RANK_A] > 0]
    m_hit = apply_epistemic_turn(initial_model, AGENT, 2, RANK_A, True)
    successors = _successor_worlds(hit_worlds, m_hit, AGENT, 2, RANK_A)
    assert len(successors) == 188


def test_choose_best_move_is_legal(initial_model, actual_state):
    move = choose_best_move(initial_model, actual_state, AGENT, depth=1)
    assert move is not None
    target, rank = move
    assert target != AGENT and actual_state[AGENT][rank] > 0
