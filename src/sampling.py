"""Monte Carlo CFR (Lanctot et al., 2009) on concrete deals.

A sampled state is (public node, player 0's card, player 1's card); the
board, when dealt, is part of the public node. Regrets live in the same
(n_cards, n_actions) arrays per public node as the full-width solvers, so
the exact best response in solver.py measures them the same way.

External sampling: the traverser tries every action at its own nodes;
chance and the opponent are sampled. Each iteration does one traversal per
player. With linear=True, iteration t's regrets and average-strategy
contributions are weighted by t (as in Linear CFR).
"""
import numpy as np

from .game import Game
from .solver import normalise, regret_matching


def payoff(game, node, cards):
    """Player 0's payoff at a terminal node for a concrete deal."""
    if node.folder >= 0:
        return -node.pot[0] if node.folder == 0 else node.pot[1]
    return game.showdown(node.board)[cards[0], cards[1]] * node.pot[0]


def deal(game, rng):
    c0, c1 = rng.choice(game.n, 2, replace=False)
    return (int(c0), int(c1))


def sample_board(game, node, cards, rng):
    """Chance node: deal a board card that neither player holds."""
    choices = [b for b in node.children if b not in cards]
    return node.children[choices[rng.integers(len(choices))]]


class ExternalSampling:
    def __init__(self, game: Game, seed=0, linear=False):
        self.game, self.rng, self.linear, self.t = game, np.random.default_rng(seed), linear, 0
        shapes = [(game.n, len(d.actions)) for d in game.decisions]
        self.regret = [np.zeros(s) for s in shapes]
        self.avg = [np.zeros(s) for s in shapes]
        self.nodes_touched = 0

    def iterate(self):
        self.t += 1
        for p in (0, 1):
            self._walk(self.game.root, deal(self.game, self.rng), p)

    def _walk(self, node, cards, p):
        self.nodes_touched += 1
        if node.kind == "terminal":
            u = payoff(self.game, node, cards)
            return u if p == 0 else -u
        if node.kind == "chance":
            return self._walk(sample_board(self.game, node, cards, self.rng), cards, p)
        me, i = node.player, node.index
        card = cards[me]
        sigma = regret_matching(self.regret[i][card : card + 1])[0]
        w = self.t if self.linear else 1.0
        if me != p:
            self.avg[i][card] += w * sigma
            a = self.rng.choice(len(sigma), p=sigma)
            return self._walk(node.children[node.actions[a]], cards, p)
        values = np.array([self._walk(node.children[a], cards, p) for a in node.actions])
        v = sigma @ values
        self.regret[i][card] += w * (values - v)
        return v

    def average_strategy(self):
        return [normalise(a) for a in self.avg]

