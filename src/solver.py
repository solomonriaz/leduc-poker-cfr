"""Counterfactual regret minimisation on the public tree, plus exact best response.

Everything is vectorised over private cards: at a decision node the
regrets are an (n_cards, n_actions) array, one row per information set.

Variants (all full-width, i.e. every iteration visits the whole tree):

- CFR          Zinkevich et al. (2007). Simultaneous updates, uniform average.
- CFR+         Tammelin (2014). Regrets floored at zero, alternating updates,
               average weighted by iteration t.
- Linear CFR   Brown & Sandholm (2019). Regrets and average weighted by t.
- DCFR         Brown & Sandholm (2019), alpha=1.5, beta=0, gamma=2: positive
               regrets discounted by t^a/(t^a+1), negative by t^b/(t^b+1),
               average contributions by (t/(t+1))^g.
"""
import numpy as np

from .game import Game


def regret_matching(regret):
    pos = np.maximum(regret, 0.0)
    total = pos.sum(1, keepdims=True)
    uniform = np.full_like(regret, 1.0 / regret.shape[1])
    return np.where(total > 0, pos / np.where(total > 0, total, 1.0), uniform)


def terminal_values(game: Game, node, reach):
    """Counterfactual values (2, n) at a terminal: v[p][card] sums payoffs over
    the opponent's cards, weighted by deal probability and opponent reach."""
    w = game.weights(node.board)
    if node.folder >= 0:
        u = np.full_like(w, -node.pot[0] if node.folder == 0 else node.pot[1])
    else:
        u = game.showdown(node.board) * node.pot[0]
    wu = w * u
    return np.stack([wu @ reach[1], -(reach[0] @ wu)])


class Solver:
    def __init__(self, game: Game, variant="cfr"):
        self.game, self.variant, self.t = game, variant, 0
        shapes = [(game.n, len(d.actions)) for d in game.decisions]
        self.regret = [np.zeros(s) for s in shapes]
        self.avg = [np.zeros(s) for s in shapes]
        self.alternate = variant != "cfr"

    def iterate(self):
        self.t += 1
        self._discount()
        players = (0, 1) if self.alternate else (None,)
        for p in players:
            ones = np.ones((2, self.game.n))
            self._walk(self.game.root, ones, p)

    def _discount(self):
        t, v = self.t, self.variant
        if v == "linear":
            # Equivalent to weighting iteration t's regret by t.
            f = (t - 1) / t if t > 1 else 0.0
            for r in self.regret:
                r *= f
        elif v == "dcfr":
            if t > 1:
                s = t - 1
                pos, neg = s**1.5 / (s**1.5 + 1), 0.5
                for r in self.regret:
                    r *= np.where(r > 0, pos, neg)

    def _avg_weight(self):
        t, v = self.t, self.variant
        if v in ("cfr+", "linear"):
            return float(t)
        if v == "dcfr":
            return float(t) ** 2  # same as scaling the sum by (t/(t+1))^2 each iteration
        return 1.0

    def _walk(self, node, reach, update):
        if node.kind == "terminal":
            return terminal_values(self.game, node, reach)
        if node.kind == "chance":
            return sum(self._walk(c, reach, update) for c in node.children.values())
        p, i = node.player, node.index
        sigma = regret_matching(self.regret[i])
        child_v = []
        for k, a in enumerate(node.actions):
            r = reach.copy()
            r[p] = reach[p] * sigma[:, k]
            child_v.append(self._walk(node.children[a], r, update))
        child_v = np.stack(child_v)  # (A, 2, n)
        v = np.empty((2, self.game.n))
        v[p] = (sigma.T * child_v[:, p]).sum(0)
        v[1 - p] = child_v[:, 1 - p].sum(0)
        if update is None or update == p:
            self.regret[i] += child_v[:, p].T - v[p][:, None]
            if self.variant == "cfr+":
                np.maximum(self.regret[i], 0.0, out=self.regret[i])
            self.avg[i] += self._avg_weight() * reach[p][:, None] * sigma
        return v

    def average_strategy(self):
        return [normalise(a) for a in self.avg]

    def current_strategy(self):
        return [regret_matching(r) for r in self.regret]


def normalise(counts):
    total = counts.sum(1, keepdims=True)
    return np.where(total > 0, counts / np.where(total > 0, total, 1.0), 1.0 / counts.shape[1])


def uniform_strategy(game):
    return [np.full((game.n, len(d.actions)), 1.0 / len(d.actions)) for d in game.decisions]


def _values(game, node, reach, strategy, br_player=None):
    """Values (2, n) of a profile. If br_player is set, that player best-responds."""
    if node.kind == "terminal":
        return terminal_values(game, node, reach)
    if node.kind == "chance":
        return sum(_values(game, c, reach, strategy, br_player) for c in node.children.values())
    p = node.player
    sigma = strategy[node.index]
    child_v = []
    for k, a in enumerate(node.actions):
        r = reach.copy()
        if p != br_player:
            r[p] = reach[p] * sigma[:, k]
        child_v.append(_values(game, node.children[a], r, strategy, br_player))
    child_v = np.stack(child_v)
    v = np.empty((2, game.n))
    v[1 - p] = child_v[:, 1 - p].sum(0)
    if p == br_player:
        # The best responder's reach is left at 1, so each card's value is
        # counterfactual and the max is taken per information set.
        v[p] = child_v[:, p].max(0)
    else:
        v[p] = (sigma.T * child_v[:, p]).sum(0)
    return v


def expected_value(game, strategy):
    """Player 0's expected payoff per hand when both play `strategy`."""
    return _values(game, game.root, np.ones((2, game.n)), strategy)[0].sum()


def best_response_value(game, strategy, player):
    return _values(game, game.root, np.ones((2, game.n)), strategy, br_player=player)[player].sum()


def nash_conv(game, strategy):
    """Sum of what each player gains by best-responding. Zero only at a Nash
    equilibrium. Exploitability is half of this (OpenSpiel's convention)."""
    return best_response_value(game, strategy, 0) + best_response_value(game, strategy, 1)


def exploitability(game, strategy):
    return nash_conv(game, strategy) / 2
