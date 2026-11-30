"""Unit tests for simplified Fisk game rules, initial deals, and state transitions."""

import pytest
from src.game_engine import (
    CARDS_PER_RANK,
    INITIAL_HAND_SIZE,
    INITIAL_PILE_SIZE,
    NUM_PLAYERS,
    NUM_RANKS,
    apply_ask,
    apply_draw,
    check_and_lay_books,
    create_initial_game_state,
    filter_consistent_deals,
    generate_initial_deals,
    generate_valid_hands,
    get_scores,
    get_valid_ranks_to_ask,
    is_game_over,
)


def test_generate_valid_hands():
    """Verify valid 2-card and 4-card hand counts under max-3-per-rank constraint."""
    two_card_hands = generate_valid_hands(INITIAL_HAND_SIZE)
    four_card_hands = generate_valid_hands(INITIAL_PILE_SIZE)

    # 4 ranks choosing 2 with repetition (and max 3): C(4+2-1, 2) = 10
    assert len(two_card_hands) == 10
    assert all(sum(h) == 2 and all(0 <= c <= 3 for c in h) for h in two_card_hands)

    # C(4+4-1, 4) = 35 minus 4 invalid hands containing 4 of a single rank = 31
    assert len(four_card_hands) == 31
    assert all(sum(h) == 4 and all(0 <= c <= 3 for c in h) for h in four_card_hands)


def test_total_initial_deals():
    """Verify the exact 4,674 initial deals across 4 players and the 4-card pile."""
    deals = generate_initial_deals()
    assert len(deals) == 4674

    for deal in deals:
        assert len(deal) == 5
        # Each player holds 2 cards, pile holds 4 cards
        for p in range(NUM_PLAYERS):
            assert sum(deal[p]) == INITIAL_HAND_SIZE
        assert sum(deal[4]) == INITIAL_PILE_SIZE

        # Every rank totals 3 cards across the entire game
        for r in range(NUM_RANKS):
            total_rank = sum(deal[p][r] for p in range(NUM_PLAYERS)) + deal[4][r]
            assert total_rank == CARDS_PER_RANK


def test_player_perspective_equivalence_bounds():
    """Verify each player's initial K_i class contains between 393 and 517 deals."""
    deals = generate_initial_deals()
    valid_hands = generate_valid_hands(INITIAL_HAND_SIZE)

    for player_idx in range(NUM_PLAYERS):
        counts = [
            len(filter_consistent_deals(deals, player_idx, hand))
            for hand in valid_hands
        ]
        assert min(counts) == 393
        assert max(counts) == 517


def test_successful_ask_and_book_completion():
    """Verify asking a player who holds the target rank transfers all copies and lays books."""
    # P0 holds 2 Aces, P1 holds 1 Ace + 1 King, P2 holds 2 Queens, P3 holds 2 Jacks, Pile has K,K,Q,J
    deal = (
        (2, 0, 0, 0),
        (1, 1, 0, 0),
        (0, 0, 2, 0),
        (0, 0, 0, 2),
        (0, 2, 1, 1),
    )
    state = create_initial_game_state(deal)

    # P0 asks P1 for Aces (rank 0) -> P1 transfers 1 Ace -> P0 completes Ace book!
    next_state, transferred = apply_ask(state, asker_idx=0, target_idx=1, rank_idx=0)

    assert transferred is True
    assert next_state[0] == (0, 0, 0, 0)  # Book laid down, 3 Aces removed from hand
    assert next_state[1] == (0, 1, 0, 0)  # P1 lost their Ace
    assert next_state[5] == (0, None, None, None)  # P0 owns rank 0 (Ace) book
    assert get_scores(next_state)[0] == 1


def test_fisk_miss_and_draw():
    """Verify 'Fisk!' response draws 1 card from pile and checks for completed books."""
    deal = (
        (1, 1, 0, 0),
        (0, 1, 1, 0),
        (0, 0, 2, 0),
        (0, 0, 0, 2),
        (2, 1, 0, 1),
    )
    state = create_initial_game_state(deal)

    # P0 asks P1 for Aces (rank 0) -> P1 has 0 Aces ("Fisk!") -> P0 draws an Ace (rank 0)
    next_state, transferred = apply_ask(
        state, asker_idx=0, target_idx=1, rank_idx=0, drawn_rank=0
    )

    assert transferred is False
    assert next_state[0] == (2, 1, 0, 0)
    assert next_state[4] == (1, 1, 0, 1)  # Pile decreased by 1 Ace


def test_illegal_moves_raise_value_error():
    """Verify invalid asks (self-ask, unheld rank, empty pile rank) raise ValueError."""
    deal = (
        (1, 1, 0, 0),
        (0, 1, 1, 0),
        (0, 0, 2, 0),
        (0, 0, 0, 2),
        (2, 1, 0, 1),
    )
    state = create_initial_game_state(deal)

    # Asking self
    with pytest.raises(ValueError):
        apply_ask(state, asker_idx=0, target_idx=0, rank_idx=0)

    # Asking for Queen (rank 2) when P0 holds 0 Queens
    with pytest.raises(ValueError):
        apply_ask(state, asker_idx=0, target_idx=1, rank_idx=2)

    # Drawing Queen (rank 2) when pile has 0 Queens
    with pytest.raises(ValueError):
        apply_draw(state, player_idx=0, drawn_rank=2)


def test_game_over_and_scores():
    """Verify game termination and final book tally when all 4 books are claimed."""
    state = (
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 2, 0, 1),  # P0 has 2 books, P2 has 1 book, P1 has 1 book
    )
    assert is_game_over(state) is True
    assert get_scores(state) == {0: 2, 1: 1, 2: 1, 3: 0}
    assert get_valid_ranks_to_ask(state, 0) == []