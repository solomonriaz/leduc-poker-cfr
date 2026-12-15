import itertools
import math

import numpy as np

from src.deep_cfr import Reservoir, advantage_strategy, features
from src.game import KUHN, LEDUC, Game
from src.sampling import ExternalSampling
from src.solver import Solver, best_response_value, expected_value, exploitability, uniform_strategy

import torch


def test_information_set_counts():
    assert Game(KUHN).infosets == 12
    assert Game(LEDUC).infosets == 936  # same as OpenSpiel's leduc_poker


def test_known_values():
    kuhn = Game(KUHN)
    assert math.isclose(exploitability(kuhn, uniform_strategy(kuhn)), 11 / 24)
    s = Solver(kuhn, "cfr+")
    for _ in range(2000):
        s.iterate()
    assert exploitability(kuhn, s.average_strategy()) < 1e-3
    assert math.isclose(expected_value(kuhn, s.average_strategy()), -1 / 18, abs_tol=1e-3)


# ---- an independent, deliberately naive Leduc implementation ----------------
RANK = lambda c: c // 2
BETS = (2, 4)


def legal(seq):
    raises = seq.count("r")
    return (["f"] if raises else []) + ["c"] + (["r"] if raises < 2 else [])


def step(state, a):
    """state = (hist list of round strings, pot [p0, p1], board or None)."""
    hist, pot, board = state
    rnd = len(hist) - 1
    seq = hist[-1]
    me = len(seq) % 2
    pot = list(pot)
    if a == "c":
        pot[me] = pot[1 - me]
    elif a == "r":
        pot[me] = pot[1 - me] + BETS[rnd]
    hist = hist[:-1] + [seq + a]
    return hist, pot, board


def status(state):
    hist, pot, board = state
    seq = hist[-1]
    if seq.endswith("f"):
        return "fold"
    if len(seq) >= 2 and seq.endswith("c"):
        return "showdown" if len(hist) == 2 else "deal"
    return "act"


def payoff0(state, cards):
    hist, pot, board = state
    seq = hist[-1]
    if seq.endswith("f"):
        folder = (len(seq) - 1) % 2
        return -pot[0] if folder == 0 else pot[1]
    s = [RANK(c) + 10 * (RANK(c) == RANK(board)) for c in cards]
    return pot[0] * np.sign(s[0] - s[1])


def key(state):
    hist, _, board = state
    return "/".join(hist), -1 if board is None else board


def naive_br_value(game, strategy, p):
    """Best-response value for player p, by explicit information sets."""
    lookup = {(d.history, d.board): d for d in game.decisions}

    def sigma(state, card):
        d = lookup[key(state)]
        row = strategy[d.index][card]
        return {"fcr"[a]: row[k] for k, a in enumerate(d.actions)}

    # Enumerate every history where p acts, with its opponent/chance weight.
    infosets = {}

    def collect(state, cards, w):
        st = status(state)
        if st in ("fold", "showdown"):
            return
        if st == "deal":
            hist, pot, _ = state
            left = [b for b in range(6) if b not in cards]
            for b in left:
                collect((hist + [""], pot, b), cards, w / len(left))
            return
        me = len(state[0][-1]) % 2
        if me == p:
            I = key(state) + (cards[p],)
            infosets.setdefault(I, []).append((state, cards, w))
            for a in legal(state[0][-1]):
                collect(step(state, a), cards, w)
        else:
            s = sigma(state, cards[me])
            for a in legal(state[0][-1]):
                collect(step(state, a), cards, w * s[a])

    deals = [c for c in itertools.permutations(range(6), 2)]
    for cards in deals:
        collect(([""], [1, 1], None), cards, 1 / 30)

    choice = {}

    def value(state, cards):
        st = status(state)
        if st in ("fold", "showdown"):
            u = payoff0(state, cards)
            return u if p == 0 else -u
        if st == "deal":
            hist, pot, _ = state
            left = [b for b in range(6) if b not in cards]
            return sum(value((hist + [""], pot, b), cards) for b in left) / len(left)
        me = len(state[0][-1]) % 2
        if me == p:
            return value(step(state, choice[key(state) + (cards[p],)]), cards)
        s = sigma(state, cards[me])
        return sum(s[a] * value(step(state, a), cards) for a in legal(state[0][-1]))

    depth = lambda I: len(I[0]) + (I[1] >= 0)
    for I in sorted(infosets, key=depth, reverse=True):
        hs = infosets[I]
        acts = legal(hs[0][0][0][-1])
        vals = {a: sum(w * value(step(s, a), c) for s, c, w in hs) for a in acts}
        choice[I] = max(vals, key=vals.get)
    return sum(value(([""], [1, 1], None), c) / 30 for c in deals)


def random_strategy(game, rng):
    out = []
    for d in game.decisions:
        r = rng.random((game.n, len(d.actions)))
        out.append(r / r.sum(1, keepdims=True))
    return out


def test_best_response_matches_naive_implementation():
    game = Game(LEDUC)
    strategy = random_strategy(game, np.random.default_rng(0))
    for p in (0, 1):
        assert math.isclose(best_response_value(game, strategy, p), naive_br_value(game, strategy, p), rel_tol=1e-9)


def test_external_sampling_improves():
    game = Game(KUHN)
    s = ExternalSampling(game, seed=0)
    for _ in range(20_000):
        s.iterate()
    assert exploitability(game, s.average_strategy()) < 0.02


def test_reservoir_is_uniform():
    rng = np.random.default_rng(0)
    counts = np.zeros(100)
    for trial in range(2000):
        r = Reservoir(10, 1, np.random.default_rng(trial))
        for i in range(100):
            r.add(i, 0, [0.0])
        counts[r.rows] += 1
    # each item kept with probability 10/100
    assert np.all(np.abs(counts / 2000 - 0.1) < 0.03)


def test_features_separate_strategic_situations():
    game = Game(LEDUC)
    X, mask = features(game)
    seen = {}
    for d in game.decisions:
        for card in range(game.n):
            if card == d.board:
                continue
            key_ = (d.history, game.rules.rank(d.board) if d.board >= 0 else -1, game.rules.rank(card))
            f = tuple(X[d.index * game.n + card].tolist())
            assert seen.setdefault(f, key_) == key_


def test_advantage_strategy_falls_back_to_best_action():
    adv = torch.tensor([[-1.0, -0.5, -2.0], [1.0, 3.0, 0.0]])
    mask = torch.tensor([[True, True, True], [False, True, True]])
    s = advantage_strategy(adv, mask)
    assert torch.allclose(s[0], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.allclose(s[1], torch.tensor([0.0, 1.0, 0.0]))
