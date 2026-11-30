"""Unit tests for EpistemicModel, modal evaluation (K, E, C), and DEL action updates."""

import pytest
from src.action_models import (
    apply_epistemic_turn,
    build_draw_action,
    product_update,
    public_announcement,
)
from src.epistemic_model import (
    EpistemicModel,
    build_initial_epistemic_model,
)
from src.game_engine import create_initial_game_state


@pytest.fixture(scope="module")
def initial_model() -> EpistemicModel:
    """Build M_0 once per test module for fast execution."""
    return build_initial_epistemic_model()


def test_initial_model_partitions_and_common_knowledge(initial_model: EpistemicModel):
    """Verify M_0 has 4,674 worlds, S5 equivalence classes, and common knowledge of 12 cards."""
    assert len(initial_model.states) == 4674

    sample_state = next(iter(initial_model.states))
    # Reflexivity: actual state is always in [s]_{K_i}
    for p in range(4):
        possible = initial_model.get_possible_states(sample_state, p)
        assert sample_state in possible
        assert 393 <= len(possible) <= 517

    # Common knowledge across all players that tautologies hold
    all_players = frozenset({0, 1, 2, 3})
    assert initial_model.models(sample_state, ("C", all_players, True)) is True

    # Player 0 knows their own exact hand, but does NOT know Player 1's hand
    p0_aces = sample_state[0][0]
    assert (
        initial_model.models(
            sample_state, ("K", 0, ("atom", "has", 0, 0, p0_aces))
        )
        is True
    )
    assert (
        initial_model.models(
            sample_state, ("K", 0, ("atom", "has", 1, 0, sample_state[1][0]))
        )
        is False
    )


def test_public_announcement_shrinks_worlds(initial_model: EpistemicModel):
    """Verify M | psi keeps only states where psi holds and makes psi common knowledge."""
    # Publicly announce Player 0 holds at least 2 Aces (rank 0)
    psi = ("atom", "has_at_least", 0, 0, 2)
    m_announced = public_announcement(initial_model, psi)

    assert 0 < len(m_announced.states) < len(initial_model.states)
    assert all(s[0][0] >= 2 for s in m_announced.states)

    sample_state = next(iter(m_announced.states))
    all_players = frozenset({0, 1, 2, 3})
    assert m_announced.models(sample_state, ("C", all_players, psi)) is True


def test_semi_private_draw_asymmetry(initial_model: EpistemicModel):
    """
    Verify product update M x E_draw:
    - The drawing player knows which rank they drew.
    - Opponents know the drawer's hand size increased, but do NOT know which rank was drawn.
    """
    # Deal where P0 holds (1, 1, 0, 0) and pile holds (2, 1, 1, 0)
    actual_deal = (
        (1, 1, 0, 0),
        (0, 1, 1, 0),
        (0, 0, 1, 1),
        (0, 0, 0, 2),
        (2, 1, 1, 0),
    )
    actual_state = create_initial_game_state(actual_deal)

    draw_action = build_draw_action(drawer_idx=0)
    m_after_draw = product_update(initial_model, draw_action)

    # Suppose P0 specifically drew an Ace (rank 0), reaching (2, 1, 0, 0)
    post_state = (
        (2, 1, 0, 0),
        (0, 1, 1, 0),
        (0, 0, 1, 1),
        (0, 0, 0, 2),
        (1, 1, 1, 0),
        (None, None, None, None),
    )
    assert post_state in m_after_draw.states

    # P0 knows they now hold 2 Aces
    assert (
        m_after_draw.models(post_state, ("K", 0, ("atom", "has", 0, 0, 2))) is True
    )
    # P1 does NOT know P0 holds 2 Aces (P0 could have drawn K or Q from the pile)
    assert (
        m_after_draw.models(post_state, ("K", 1, ("atom", "has", 0, 0, 2))) is False
    )


def test_queen_inference_after_fisk_turn(initial_model: EpistemicModel):
    """
    Verify the worked DEL example:
    - P0 holds {Q, J}, asks P1 for Queens (rank 2), and hears 'Fisk!'.
    - P2 holds {Q, Q} and deduces K_2(has_at_least(P0, Q, 1)) AND K_2(has(P1, Q, 0)).
    """
    m_after_turn = apply_epistemic_turn(
        initial_model,
        asker_idx=0,
        target_idx=1,
        rank_idx=2,
        cards_transferred=False,
    )

    # Find a surviving state where P0 holds at least 1 Queen and P2 holds 2 Queens
    target_state = next(
        s for s in m_after_turn.states if s[0][2] >= 1 and s[2] == (0, 0, 2, 0)
    )

    # P2 knows P0 holds at least 1 Queen (from P0's ask announcement)
    assert (
        m_after_turn.models(
            target_state, ("K", 2, ("atom", "has_at_least", 0, 2, 1))
        )
        is True
    )
    # P2 knows P1 holds 0 Queens (from P1's 'Fisk!' response)
    assert (
        m_after_turn.models(target_state, ("K", 2, ("atom", "has", 1, 2, 0)))
        is True
    )
    # P2 knows the pile holds 0 Queens (since 1 + 0 + 2 + 0 = 3 Queens accounted for)
    assert (
        m_after_turn.models(target_state, ("K", 2, ("atom", "pile_has", 2, 0)))
        is True
    )