"""Game rules, 4,674 initial deals generator, and state transitions for simplified Fisk."""

from collections import Counter
from itertools import product
from typing import Dict, List, Set, Tuple

RANKS = ("A", "K", "Q", "J")
NUM_PLAYERS = 4
CARDS_PER_RANK = 3