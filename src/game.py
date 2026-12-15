"""Two-player limit poker games small enough to solve exactly: Kuhn and Leduc.

The game tree is stored as a *public* tree: a node is the betting history
(and the board card, if dealt). The private cards are not part of the node.
Every quantity is a vector over the acting player's possible private cards,
so one pass over ~1,000 public nodes covers all 936 Leduc information sets.

Card indices: Leduc has 6 cards, J J Q Q K K (rank = index // 2).
Kuhn has 3 cards, J Q K (rank = index).
"""
from dataclasses import dataclass, field

import numpy as np

FOLD, CALL, RAISE = 0, 1, 2
ACTION_CHAR = "fcr"


@dataclass(frozen=True)
class Rules:
    name: str
    ranks: int
    copies: int  # cards of each rank
    bets: tuple  # fixed raise size in each betting round
    max_raises: int
    ante: int = 1

    @property
    def cards(self):
        return self.ranks * self.copies

    def rank(self, card):
        return card // self.copies


KUHN = Rules("kuhn", ranks=3, copies=1, bets=(1,), max_raises=1)
LEDUC = Rules("leduc", ranks=3, copies=2, bets=(2, 4), max_raises=2)


@dataclass
class Node:
    """A public state. kind is 'decision', 'chance' (deal the board) or 'terminal'."""

    kind: str
    history: str  # e.g. "rc/cr"; "/" separates rounds
    board: int = -1  # board card index, -1 if not dealt
    player: int = -1
    actions: tuple = ()
    children: dict = field(default_factory=dict)
    pot: tuple = (0, 0)  # chips each player has put in
    folder: int = -1  # who folded, for fold terminals
    index: int = -1  # position in Game.decisions


class Game:
    def __init__(self, rules: Rules):
        self.rules = rules
        n = rules.cards
        self.n = n
        self.decisions: list[Node] = []
        self.root = self._build("", -1, 0, (rules.ante, rules.ante))
        # Probability of each (my card, their card) deal, and of each board
        # given both private cards. Card removal is included.
        self.deal = np.full((n, n), 1.0 / (n * (n - 1)))
        np.fill_diagonal(self.deal, 0.0)
        self.infosets = sum(
            n if node.board < 0 else n - 1 for node in self.decisions
        )

    # ---- tree construction -------------------------------------------------
    def _build(self, history, board, round_, pot):
        rules = self.rules
        current = history.split("/")[-1]
        player = len(current) % 2
        raises = current.count("r")
        actions = [CALL]
        if raises:
            actions.insert(0, FOLD)
        if raises < rules.max_raises:
            actions.append(RAISE)
        node = Node("decision", history, board, player, tuple(actions), pot=pot)
        node.index = len(self.decisions)
        self.decisions.append(node)
        for a in actions:
            h = history + ACTION_CHAR[a]
            if a == FOLD:
                node.children[a] = Node("terminal", h, board, pot=pot, folder=player)
                continue
            new = list(pot)
            other = new[1 - player]
            if a == CALL:
                new[player] = other
            else:
                new[player] = other + rules.bets[round_]
            new = tuple(new)
            seq = h.split("/")[-1]
            round_over = a == CALL and len(seq) >= 2
            if not round_over:
                node.children[a] = self._build(h, board, round_, new)
            elif round_ + 1 < len(rules.bets):
                chance = Node("chance", h + "/", pot=new)
                for b in range(self.n):
                    chance.children[b] = self._build(h + "/", b, round_ + 1, new)
                node.children[a] = chance
            else:
                node.children[a] = Node("terminal", h, board, pot=new)
        return node

    # ---- payoffs -------------------------------------------------------------
    def showdown(self, board):
        """sign[i, j] = +1 if card i beats card j at showdown, -1 if it loses, 0 tie.

        With a board, a pair with the board wins; otherwise the higher rank wins.
        """
        r = np.arange(self.n) // self.rules.copies
        strength = r.astype(float)
        if board >= 0:
            strength = strength + 10.0 * (r == r[board])
        return np.sign(strength[:, None] - strength[None, :])

    def weights(self, board):
        """w[i, j]: probability that player 0 holds i, player 1 holds j and, if
        board >= 0, that the board is `board`. Zero where cards collide."""
        if board < 0:
            return self.deal
        w = self.deal / (self.n - 2)
        w = w.copy()
        w[board, :] = 0.0
        w[:, board] = 0.0
        return w
