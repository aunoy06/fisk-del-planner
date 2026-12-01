"""Baseline agents (Random, Heuristic) and the DEL Epistemic agent."""

from abc import ABC, abstractmethod
import random
from typing import List, Optional, Tuple
from src.epistemic_model import EpistemicModel
from src.game_engine import GameState
from src.planner import Move, choose_best_move, get_legal_moves


class BaseAgent(ABC):
    """Abstract base class for all Fisk players."""

    def __init__(self, agent_id: int, name: Optional[str] = None):
        self.agent_id = agent_id
        self.name = name or f"{self.__class__.__name__}_{agent_id}"

    @abstractmethod
    def select_move(
        self, model: Optional[EpistemicModel], actual_state: GameState
    ) -> Optional[Move]:
        """Choose a legal (target_idx, rank_idx) move, or None if no legal move exists."""


class RandomAgent(BaseAgent):
    """Baseline 1: Selects uniformly at random among all legal moves."""

    def __init__(self, agent_id: int, seed: Optional[int] = None):
        super().__init__(agent_id, name=f"Random_P{agent_id}")
        self.rng = random.Random(seed)

    def select_move(
        self, model: Optional[EpistemicModel], actual_state: GameState
    ) -> Optional[Move]:
        legal_moves = get_legal_moves(actual_state, self.agent_id)
        if not legal_moves:
            return None
        return self.rng.choice(legal_moves)


class HeuristicAgent(BaseAgent):
    """
    Baseline 2: Simple non-epistemic heuristic player.
    - Prefers asking for ranks where it already holds 2 cards (1 away from a book).
    - Targets opponents with the largest hand sizes (higher probability of holding cards).
    - Does not maintain an epistemic model or reason about information leaks.
    """

    def __init__(self, agent_id: int, seed: Optional[int] = None):
        super().__init__(agent_id, name=f"Heuristic_P{agent_id}")
        self.rng = random.Random(seed)

    def select_move(
        self, model: Optional[EpistemicModel], actual_state: GameState
    ) -> Optional[Move]:
        legal_moves = get_legal_moves(actual_state, self.agent_id)
        if not legal_moves:
            return None

        own_hand = actual_state[self.agent_id]
        scored_moves: List[Tuple[float, Move]] = []

        for target_idx, rank_idx in legal_moves:
            rank_score = 3.0 if own_hand[rank_idx] == 2 else 1.0
            target_hand_size = sum(actual_state[target_idx])
            total_score = rank_score + (0.5 * target_hand_size)
            scored_moves.append((total_score, (target_idx, rank_idx)))

        max_score = max(score for score, _ in scored_moves)
        best_candidates = [move for score, move in scored_moves if score == max_score]
        return self.rng.choice(best_candidates)


class EpistemicAgent(BaseAgent):
    """
    DEL Epistemic Planning Agent:
    Uses the shared EpistemicModel M = (S, pi, K_1..K_4) and bounded lookahead search
    to maximize book expectations while accounting for information leaks to opponents.
    """

    def __init__(
        self,
        agent_id: int,
        depth: int = 1,
        leak_penalty: float = 2.0,
        simulate_opponent_reply: bool = False,
        label: Optional[str] = None,
    ):
        tag = label or f"Epistemic_d{depth}_lp{leak_penalty:g}"
        super().__init__(agent_id, name=f"{tag}_P{agent_id}")
        self.depth = depth
        self.leak_penalty = leak_penalty
        self.simulate_opponent_reply = simulate_opponent_reply

    def select_move(
        self, model: Optional[EpistemicModel], actual_state: GameState
    ) -> Optional[Move]:
        if model is None:
            raise ValueError("EpistemicAgent requires a valid EpistemicModel.")
        return choose_best_move(
            model,
            actual_state,
            self.agent_id,
            depth=self.depth,
            leak_penalty=self.leak_penalty,
            simulate_opponent_reply=self.simulate_opponent_reply,
        )