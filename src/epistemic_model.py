"""Epistemic model (S, pi, K_i), observation signatures, and modal formula evaluator."""

from collections import deque
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple, Union
from src.game_engine import (
    CARDS_PER_RANK,
    GameState,
    Hand,
    NUM_PLAYERS,
    NUM_RANKS,
    RANKS,
    create_initial_game_state,
    generate_initial_deals,
)

# Formula AST representation:
# - True / False (for Top / Bottom)
# - ("atom", prop_name, *args)
# - ("not", phi)
# - ("and", phi1, phi2)
# - ("or", phi1, phi2)
# - ("implies", phi1, phi2)
# - ("K", agent_id, phi)
# - ("E", frozenset_of_agents, phi)
# - ("C", frozenset_of_agents, phi)
Formula = Union[bool, Tuple[Any, ...]]

# Public + private observation signature for agent i in a given GameState:
# (own_hand, all_hand_sizes, pile_size, books_owner)
ObservationSignature = Tuple[Hand, Tuple[int, ...], int, Tuple[Optional[int], ...]]


def get_observation_signature(state: GameState, agent_id: int) -> ObservationSignature:
    """
    Compute agent_id's observation in state.
    Public info: all hand sizes, pile size, completed books.
    Private info: agent_id's exact hand.
    """
    own_hand = state[agent_id]
    hand_sizes = tuple(sum(state[p]) for p in range(NUM_PLAYERS))
    pile_size = sum(state[4])
    books_owner = state[5]
    return (own_hand, hand_sizes, pile_size, books_owner)


def evaluate_atom(state: GameState, atom: Tuple[Any, ...]) -> bool:
    """
    Evaluate atomic propositions pi(s)(p) directly from GameState.
    Supported atoms:
      - ("atom", "has", player_id, rank_idx, exact_count)
      - ("atom", "has_at_least", player_id, rank_idx, min_count)
      - ("atom", "pile_has", rank_idx, exact_count)
      - ("atom", "pile_at_least", rank_idx, min_count)
      - ("atom", "book_owner", rank_idx, player_id_or_none)
    """
    pred = atom[1]
    if pred == "has":
        _, _, player_id, rank_idx, count = atom
        return state[player_id][rank_idx] == count
    if pred == "has_at_least":
        _, _, player_id, rank_idx, min_count = atom
        return state[player_id][rank_idx] >= min_count
    if pred == "pile_has":
        _, _, rank_idx, count = atom
        return state[4][rank_idx] == count
    if pred == "pile_at_least":
        _, _, rank_idx, min_count = atom
        return state[4][rank_idx] >= min_count
    if pred == "book_owner":
        _, _, rank_idx, owner = atom
        return state[5][rank_idx] == owner

    raise ValueError(f"Unknown atomic proposition: {atom}")


class EpistemicModel:
    """
    Epistemic model M = (S, pi, K_1, ..., K_n) for simplified Fisk.
    Equivalence relations K_i are stored implicitly via partition classes
    indexed by each agent's observation signature for fast lookup.
    """

    def __init__(self, states: Iterable[GameState]):
        self.states: Set[GameState] = set(states)
        self._partitions: Dict[int, Dict[ObservationSignature, FrozenSet[GameState]]] = {}
        self._state_to_sig: Dict[int, Dict[GameState, ObservationSignature]] = {}
        self._build_equivalence_classes()

    def _build_equivalence_classes(self) -> None:
        """Partition S into equivalence classes for each agent i in {0..NUM_PLAYERS-1}."""
        for agent_id in range(NUM_PLAYERS):
            buckets: Dict[ObservationSignature, Set[GameState]] = {}
            sig_map: Dict[GameState, ObservationSignature] = {}
            for s in self.states:
                sig = get_observation_signature(s, agent_id)
                sig_map[s] = sig
                buckets.setdefault(sig, set()).add(s)

            self._partitions[agent_id] = {
                sig: frozenset(eq_class) for sig, eq_class in buckets.items()
            }
            self._state_to_sig[agent_id] = sig_map

    def get_possible_states(self, state: GameState, agent_id: int) -> FrozenSet[GameState]:
        """Return [s]_{K_i}: all states agent_id considers possible from `state`."""
        sig = self._state_to_sig[agent_id][state]
        return self._partitions[agent_id][sig]

    def get_reachable_group_states(
        self, state: GameState, group: Iterable[int]
    ) -> Set[GameState]:
        """
        Compute the transitive closure of union_{i in G} K_i starting from `state`.
        Used to evaluate Common Knowledge C_G(phi).
        """
        group_list = list(group)
        visited: Set[GameState] = {state}
        queue: deque[GameState] = deque([state])

        while queue:
            curr = queue.popleft()
            for agent_id in group_list:
                for neighbor in self.get_possible_states(curr, agent_id):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
        return visited

    def models(self, state: GameState, formula: Formula) -> bool:
        """Evaluate (M, s) |= phi according to Definition 3."""
        if isinstance(formula, bool):
            return formula

        op = formula[0]

        if op == "atom":
            return evaluate_atom(state, formula)

        if op == "not":
            return not self.models(state, formula[1])

        if op == "and":
            return self.models(state, formula[1]) and self.models(state, formula[2])

        if op == "or":
            return self.models(state, formula[1]) or self.models(state, formula[2])

        if op == "implies":
            return (not self.models(state, formula[1])) or self.models(state, formula[2])

        if op == "K":
            _, agent_id, subformula = formula
            return all(
                self.models(t, subformula)
                for t in self.get_possible_states(state, agent_id)
            )

        if op == "E":
            _, group, subformula = formula
            return all(
                self.models(state, ("K", agent_id, subformula))
                for agent_id in group
            )

        if op == "C":
            _, group, subformula = formula
            reachable = self.get_reachable_group_states(state, group)
            return all(self.models(t, subformula) for t in reachable)

        raise ValueError(f"Unsupported formula operator: {op}")

    def filter_states(self, formula: Formula) -> Set[GameState]:
        """Return {s in S | (M, s) |= formula}."""
        return {s for s in self.states if self.models(s, formula)}


def build_initial_epistemic_model() -> EpistemicModel:
    """Construct the initial epistemic model M_0 over all 4,674 initial deals."""
    initial_states = [create_initial_game_state(d) for d in generate_initial_deals()]
    return EpistemicModel(initial_states)