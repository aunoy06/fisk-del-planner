"""Public announcements (M | psi) and action model product updates (M x E)."""

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple
from src.epistemic_model import EpistemicModel, Formula
from src.game_engine import (
    GameState,
    NUM_PLAYERS,
    NUM_RANKS,
    apply_draw,
    check_and_lay_books,
)


@dataclass(frozen=True)
class ActionEvent:
    """
    An event e = <pre(e); post(e)> in an Action Model (Definition 4).
    - name: human-readable identifier (e.g., 'draw_A')
    - precondition: DEL Formula that must hold in state s for (s, e) to survive
    - postcondition: state transition function mapping s -> s'
    """

    name: str
    precondition: Formula
    postcondition: Callable[[GameState], GameState]


class ActionModel:
    """
    Action model E = (E, Q_1, ..., Q_n) where Q_i is an equivalence relation on E.
    """

    def __init__(
        self,
        events: List[ActionEvent],
        indistinguishability: Dict[int, Set[Tuple[str, str]]],
    ):
        self.events = events
        self.event_map: Dict[str, ActionEvent] = {e.name: e for e in events}
        self.Q: Dict[int, Set[Tuple[str, str]]] = indistinguishability


def public_announcement(model: EpistemicModel, psi: Formula) -> EpistemicModel:
    """
    Compute M | psi (Definition 3): restrict S to {t in S | (M, t) |= psi}.
    Observation signatures automatically recompute K_i partitions on the restricted set.
    """
    surviving_states = model.filter_states(psi)
    return EpistemicModel(surviving_states)


def product_update(model: EpistemicModel, action_model: ActionModel) -> EpistemicModel:
    """
    Compute M x E (Definition 4):
    New states are {(s, e) | (M, s) |= pre(e)} mapped through post(e).
    Because our state representation tracks hands, pile size, and books,
    computing observation signatures on the resulting GameStates preserves
    ((s, e), (t, f)) in K'_i iff (s, t) in K_i and (e, f) in Q_i.
    """
    new_states: Set[GameState] = set()
    for s in model.states:
        for event in action_model.events:
            if model.models(s, event.precondition):
                updated_state = event.postcondition(s)
                new_states.add(updated_state)
    return EpistemicModel(new_states)


# ---------------------------------------------------------------------------
# Fisk-Specific DEL Move Constructors
# ---------------------------------------------------------------------------


def build_ask_announcement(asker_idx: int, rank_idx: int) -> Formula:
    """Asking for rank_idx publicly announces asker_idx holds at least 1 copy."""
    return ("atom", "has_at_least", asker_idx, rank_idx, 1)


def build_transfer_action(
    asker_idx: int, target_idx: int, rank_idx: int
) -> ActionModel:
    """
    Public action model when target_idx holds >= 1 card of rank_idx:
    transfers all copies of rank_idx from target_idx to asker_idx.
    """

    def transfer_post(state: GameState) -> GameState:
        hands = [list(state[i]) for i in range(NUM_PLAYERS)]
        count = hands[target_idx][rank_idx]
        hands[target_idx][rank_idx] = 0
        hands[asker_idx][rank_idx] += count
        updated: GameState = (
            tuple(hands[0]),  # type: ignore[arg-type]
            tuple(hands[1]),  # type: ignore[arg-type]
            tuple(hands[2]),  # type: ignore[arg-type]
            tuple(hands[3]),  # type: ignore[arg-type]
            state[4],
            state[5],
        )
        return check_and_lay_books(updated)

    event = ActionEvent(
        name=f"transfer_r{rank_idx}_p{target_idx}_to_p{asker_idx}",
        precondition=("atom", "has_at_least", target_idx, rank_idx, 1),
        postcondition=transfer_post,
    )
    indist = {p: {(event.name, event.name)} for p in range(NUM_PLAYERS)}
    return ActionModel([event], indist)


def build_draw_action(drawer_idx: int) -> ActionModel:
    """
    Semi-private action model for drawing 1 card from the pile:
    - One event e_r per rank r in {0..3} with precondition pile_at_least(r, 1).
    - drawer_idx distinguishes all events (Q_drawer is diagonal).
    - Opponents cannot distinguish which rank was drawn (Q_other = E x E).
    """
    events: List[ActionEvent] = []
    for r in range(NUM_RANKS):
        events.append(
            ActionEvent(
                name=f"draw_r{r}_by_p{drawer_idx}",
                precondition=("atom", "pile_at_least", r, 1),
                postcondition=lambda s, rank=r: apply_draw(s, drawer_idx, rank),
            )
        )

    event_names = [e.name for e in events]
    indist: Dict[int, Set[Tuple[str, str]]] = {}
    for p in range(NUM_PLAYERS):
        if p == drawer_idx:
            indist[p] = {(name, name) for name in event_names}
        else:
            indist[p] = {(n1, n2) for n1 in event_names for n2 in event_names}

    return ActionModel(events, indist)


def apply_epistemic_turn(
    model: EpistemicModel,
    asker_idx: int,
    target_idx: int,
    rank_idx: int,
    cards_transferred: bool,
) -> EpistemicModel:
    """
    Update the EpistemicModel after a complete ask-and-response interaction:
    1. Public announcement that asker_idx holds rank_idx.
    2. If cards_transferred is True: public product update transferring rank_idx.
    3. If cards_transferred is False ('Fisk!'):
       - Public announcement that target_idx holds 0 of rank_idx.
       - Semi-private product update for asker_idx drawing from the pile (if non-empty).
    """
    # Step 1: Asker must hold rank_idx
    m1 = public_announcement(model, build_ask_announcement(asker_idx, rank_idx))

    # Step 2a: Target had the rank and handed it over
    if cards_transferred:
        transfer_model = build_transfer_action(asker_idx, target_idx, rank_idx)
        return product_update(m1, transfer_model)

    # Step 2b: "Fisk!" -> Target has 0 of rank_idx
    no_card_psi: Formula = ("atom", "has", target_idx, rank_idx, 0)
    m2 = public_announcement(m1, no_card_psi)

    # Draw from pile if any surviving world still has cards in the pile
    has_pile = any(sum(s[4]) > 0 for s in m2.states)
    if has_pile:
        draw_model = build_draw_action(asker_idx)
        return product_update(m2, draw_model)

    return m2