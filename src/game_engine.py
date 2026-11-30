"""Game rules, 4,674 initial deals generator, and state transitions for simplified Fisk."""

from itertools import product
from typing import Dict, List, Optional, Set, Tuple

RANKS: Tuple[str, ...] = ("A", "K", "Q", "J")
NUM_RANKS: int = len(RANKS)
NUM_PLAYERS: int = 4
CARDS_PER_RANK: int = 3
INITIAL_HAND_SIZE: int = 2
INITIAL_PILE_SIZE: int = 4

# A location's cards are represented as a 4-tuple of rank counts: (A, K, Q, J)
Hand = Tuple[int, int, int, int]
# Full state: (p0_hand, p1_hand, p2_hand, p3_hand, pile, books_owner)
# books_owner maps each rank index (0..3) to player_id (0..3) or None if uncompleted
BooksOwner = Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]
DealState = Tuple[Hand, Hand, Hand, Hand, Hand]
GameState = Tuple[Hand, Hand, Hand, Hand, Hand, BooksOwner]


def generate_valid_hands(num_cards: int) -> List[Hand]:
    """Generate all valid rank-count tuples summing to num_cards (max 3 per rank)."""
    return [
        hand
        for hand in product(range(CARDS_PER_RANK + 1), repeat=NUM_RANKS)
        if sum(hand) == num_cards
    ]


def generate_initial_deals() -> Set[DealState]:
    """Generate all 4,674 valid initial deals across 4 players and the pile."""
    player_hands = generate_valid_hands(INITIAL_HAND_SIZE)
    pile_hands = generate_valid_hands(INITIAL_PILE_SIZE)

    valid_deals: Set[DealState] = set()
    for p0, p1, p2, p3 in product(player_hands, repeat=NUM_PLAYERS):
        # Compute required pile counts so each rank totals CARDS_PER_RANK (3)
        pile = tuple(
            CARDS_PER_RANK - (p0[r] + p1[r] + p2[r] + p3[r])
            for r in range(NUM_RANKS)
        )
        if all(0 <= count <= CARDS_PER_RANK for count in pile) and sum(pile) == INITIAL_PILE_SIZE:
            valid_deals.add((p0, p1, p2, p3, pile))  # type: ignore[arg-type]

    return valid_deals


def filter_consistent_deals(
    deals: Set[DealState], player_idx: int, known_hand: Hand
) -> Set[DealState]:
    """Return all deals consistent with player_idx holding known_hand."""
    return {deal for deal in deals if deal[player_idx] == known_hand}


def create_initial_game_state(deal: DealState) -> GameState:
    """Wrap a 5-tuple deal into a full GameState with empty completed books."""
    return (*deal, (None, None, None, None))


def check_and_lay_books(state: GameState) -> GameState:
    """Lay down any completed 3-card books and remove those cards from the player's hand."""
    hands = [list(state[i]) for i in range(NUM_PLAYERS)]
    pile = state[4]
    books = list(state[5])

    for p in range(NUM_PLAYERS):
        for r in range(NUM_RANKS):
            if hands[p][r] == CARDS_PER_RANK:
                hands[p][r] = 0
                books[r] = p

    return (
        tuple(hands[0]),  # type: ignore[arg-type]
        tuple(hands[1]),  # type: ignore[arg-type]
        tuple(hands[2]),  # type: ignore[arg-type]
        tuple(hands[3]),  # type: ignore[arg-type]
        pile,
        tuple(books),     # type: ignore[arg-type]
    )


def get_valid_ranks_to_ask(state: GameState, player_idx: int) -> List[int]:
    """Return rank indices player_idx currently holds (and can legally ask for)."""
    hand = state[player_idx]
    return [r for r in range(NUM_RANKS) if hand[r] > 0]


def apply_draw(state: GameState, player_idx: int, drawn_rank: int) -> GameState:
    """Move one card of drawn_rank from the pile to player_idx's hand and check books."""
    if state[4][drawn_rank] <= 0:
        raise ValueError(f"Rank {RANKS[drawn_rank]} is not available in the pile.")

    hands = [list(state[i]) for i in range(NUM_PLAYERS)]
    pile = list(state[4])

    pile[drawn_rank] -= 1
    hands[player_idx][drawn_rank] += 1

    updated: GameState = (
        tuple(hands[0]),  # type: ignore[arg-type]
        tuple(hands[1]),  # type: ignore[arg-type]
        tuple(hands[2]),  # type: ignore[arg-type]
        tuple(hands[3]),  # type: ignore[arg-type]
        tuple(pile),      # type: ignore[arg-type]
        state[5],
    )
    return check_and_lay_books(updated)


def apply_ask(
    state: GameState,
    asker_idx: int,
    target_idx: int,
    rank_idx: int,
    drawn_rank: Optional[int] = None,
) -> Tuple[GameState, bool]:
    """
    Execute an ask move: asker_idx asks target_idx for rank_idx.
    - If target holds rank_idx: transfers all copies, checks books, returns (new_state, True).
    - Otherwise ('Fisk!'): draws drawn_rank if pile is non-empty, returns (new_state, False).
    """
    if asker_idx == target_idx:
        raise ValueError("A player cannot ask themselves.")
    if state[asker_idx][rank_idx] <= 0:
        raise ValueError(f"Player {asker_idx} does not hold rank {RANKS[rank_idx]}.")

    hands = [list(state[i]) for i in range(NUM_PLAYERS)]
    pile = state[4]
    books = state[5]

    target_count = hands[target_idx][rank_idx]
    if target_count > 0:
        hands[target_idx][rank_idx] = 0
        hands[asker_idx][rank_idx] += target_count
        updated: GameState = (
            tuple(hands[0]),  # type: ignore[arg-type]
            tuple(hands[1]),  # type: ignore[arg-type]
            tuple(hands[2]),  # type: ignore[arg-type]
            tuple(hands[3]),  # type: ignore[arg-type]
            pile,
            books,
        )
        return check_and_lay_books(updated), True

    # "Fisk!": draw from pile if cards remain
    if sum(pile) > 0:
        if drawn_rank is None:
            raise ValueError("drawn_rank must be provided when pile is non-empty on Fisk.")
        return apply_draw(state, asker_idx, drawn_rank), False

    return state, False


def is_game_over(state: GameState) -> bool:
    """The game ends when all four books are laid down."""
    return all(owner is not None for owner in state[5])


def get_scores(state: GameState) -> Dict[int, int]:
    """Return the number of completed books per player."""
    scores = {p: 0 for p in range(NUM_PLAYERS)}
    for owner in state[5]:
        if owner is not None:
            scores[owner] += 1
    return scores