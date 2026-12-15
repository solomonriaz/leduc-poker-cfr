"""Deep CFR (Brown, Lerer, Gross & Sandholm, 2019) for Leduc poker.

Per iteration t and player p:
  1. K external-sampling traversals. The traverser's strategy comes from
     regret matching on its *advantage network*'s outputs. Each visited
     traverser information set adds (features, t, sampled regrets) to a
     reservoir buffer; each opponent information set adds (features, t,
     opponent strategy) to the strategy buffer.
  2. The advantage network is retrained from scratch on its buffer, with
     the loss weighted by t (Linear CFR weighting).
After the last iteration a *policy network* is trained on the strategy
buffer; it is the final agent.

Leduc has only 936 information sets, so at the start of each iteration the
advantage networks are evaluated on all of them and the traversals read
those tables. This changes nothing about the algorithm (the networks are
fixed during an iteration) but makes traversals cheap. It also lets us
compute the exact linearly weighted average of the networks' strategies
(the quantity the policy network is trained to imitate, as in Single Deep
CFR, Steinberger 2019), so the error from function approximation and the
error from the final distillation step can be measured separately.
"""
import numpy as np
import torch
from torch import nn

from .game import Game
from .sampling import deal, payoff, sample_board
from .solver import normalise

N_ACTIONS = 3


def features(game: Game):
    """Feature rows for every (decision node, card) pair, the legal-action
    mask for each, and a lookup table node.index -> row of card 0."""
    rows, masks = [], []
    for d in game.decisions:
        rounds = d.history.split("/")
        for card in range(game.n):
            f = np.zeros(3 + 3 + 16 + 1, dtype=np.float32)
            rank = game.rules.rank(card)
            f[rank] = 1
            if d.board >= 0:
                f[3 + game.rules.rank(d.board)] = 1
                f[22] = float(rank == game.rules.rank(d.board))
            for r, seq in enumerate(rounds):
                for j, ch in enumerate(seq[:4]):
                    f[6 + 8 * r + 2 * j + (ch == "r")] = 1
            rows.append(f)
            m = np.zeros(N_ACTIONS, dtype=bool)
            m[list(d.actions)] = True
            masks.append(m)
    return torch.tensor(np.array(rows)), torch.tensor(np.array(masks))


def mlp(n_in, hidden=128):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, N_ACTIONS))


class Reservoir:
    """Fixed-size uniform sample of everything ever added (Vitter's algorithm R)."""

    def __init__(self, capacity, width, rng):
        self.rows = np.zeros(capacity, dtype=np.int64)
        self.t = np.zeros(capacity, dtype=np.float32)
        self.y = np.zeros((capacity, width), dtype=np.float32)
        self.cap, self.seen, self.rng = capacity, 0, rng

    def add(self, row, t, y):
        if self.seen < self.cap:
            j = self.seen
        else:
            j = self.rng.integers(self.seen + 1)
        self.seen += 1
        if j < self.cap:
            self.rows[j], self.t[j], self.y[j] = row, t, y

    def __len__(self):
        return min(self.seen, self.cap)


def advantage_strategy(adv, mask):
    """Regret matching on predicted advantages. If none is positive, play the
    action with the highest advantage (Brown et al., 2019, sec. 4)."""
    adv = adv.masked_fill(~mask, -np.inf)
    pos = adv.clamp(min=0).nan_to_num(0.0)
    total = pos.sum(1, keepdim=True)
    greedy = torch.nn.functional.one_hot(adv.argmax(1), N_ACTIONS).float()
    return torch.where(total > 0, pos / total.clamp(min=1e-12), greedy)


class DeepCFR:
    def __init__(self, game: Game, traversals=1000, train_steps=1500, batch=2048, lr=1e-3,
                 buffer=1_000_000, hidden=128, seed=0):
        self.game, self.K, self.steps, self.batch, self.lr, self.hidden = game, traversals, train_steps, batch, lr, hidden
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.X, self.mask = features(game)
        self.adv_buffers = [Reservoir(buffer, N_ACTIONS, self.rng) for _ in range(2)]
        self.strategy_buffer = Reservoir(buffer, N_ACTIONS, self.rng)
        self.adv_nets = [None, None]
        self.t = 0
        self.tables = [self._table(None), self._table(None)]  # uniform-free start: zero advantages
        self.avg = [np.zeros((game.n, len(d.actions))) for d in game.decisions]
        self.traversal_count = 0

    def row(self, node, card):
        return node.index * self.game.n + card

    @torch.no_grad()
    def _table(self, net):
        adv = torch.zeros(len(self.X), N_ACTIONS) if net is None else net(self.X)
        return advantage_strategy(adv, self.mask).numpy()

    def strategy_from_table(self, table):
        """Per-node (n_cards, n_actions) arrays, as solver.py expects."""
        out = []
        for d in self.game.decisions:
            block = table[d.index * self.game.n : (d.index + 1) * self.game.n]
            out.append(block[:, list(d.actions)])
        return out

    def iterate(self):
        self.t += 1
        current = [self.strategy_from_table(tb) for tb in self.tables]
        profile = [current[d.player][d.index] for d in self.game.decisions]
        self._accumulate_average(profile)
        for p in (0, 1):
            for _ in range(self.K):
                self._traverse(self.game.root, deal(self.game, self.rng), p)
                self.traversal_count += 1
            self.adv_nets[p] = self._train(self.adv_buffers[p], masked=True)
            self.tables[p] = self._table(self.adv_nets[p])
        return profile

    def _accumulate_average(self, profile):
        """Exact linear-weighted average of the iteration strategies, weighted
        by each player's own reach (what the policy network approximates)."""
        reach = own_reach(self.game, profile)
        for d in self.game.decisions:
            self.avg[d.index] += self.t * reach[d.index][:, None] * profile[d.index]

    def _traverse(self, node, cards, p):
        game = self.game
        if node.kind == "terminal":
            u = payoff(game, node, cards)
            return u if p == 0 else -u
        if node.kind == "chance":
            return self._traverse(sample_board(game, node, cards, self.rng), cards, p)
        me = node.player
        r = self.row(node, cards[me])
        sigma = self.tables[me][r]
        if me != p:
            self.strategy_buffer.add(r, self.t, sigma)
            a = self.rng.choice(N_ACTIONS, p=sigma)
            return self._traverse(node.children[a], cards, p)
        values = np.zeros(N_ACTIONS)
        for a in node.actions:
            values[a] = self._traverse(node.children[a], cards, p)
        v = sigma @ values
        regret = np.where(self.mask[r].numpy(), values - v, 0.0)
        self.adv_buffers[p].add(r, self.t, regret)
        return v

    def _train(self, buf, masked):
        """Fit a fresh network to a buffer by t-weighted MSE."""
        net = mlp(self.X.shape[1], self.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        n = len(buf)
        rows = torch.from_numpy(buf.rows[:n])
        t = torch.from_numpy(buf.t[:n])
        y = torch.from_numpy(buf.y[:n])
        for _ in range(self.steps):
            idx = torch.randint(n, (min(self.batch, n),))
            pred = net(self.X[rows[idx]])
            m = self.mask[rows[idx]].float()
            w = t[idx] / t[idx].mean()
            loss = (w[:, None] * m * (pred - y[idx]) ** 2).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net

    def policy_network(self, steps=None):
        """Train the final policy network on the strategy buffer; returns its
        strategy as per-node arrays."""
        saved = self.steps
        if steps:
            self.steps = steps
        net = self._train(self.strategy_buffer, masked=True)
        self.steps = saved
        with torch.no_grad():
            logits = net(self.X)
            probs = logits.clamp(min=0).masked_fill(~self.mask, 0)
            total = probs.sum(1, keepdim=True)
            uniform = self.mask.float() / self.mask.float().sum(1, keepdim=True)
            table = torch.where(total > 0, probs / total.clamp(min=1e-12), uniform).numpy()
        return self.strategy_from_table(table)

    def average_strategy(self):
        return [normalise(a) for a in self.avg]


def own_reach(game, profile):
    """reach[node.index][card]: probability that the player acting at the node
    plays to it holding `card` (their own actions only)."""
    reach = [None] * len(game.decisions)

    def walk(node, r):
        if node.kind == "terminal":
            return
        if node.kind == "chance":
            for c in node.children.values():
                walk(c, r)
            return
        p = node.player
        reach[node.index] = r[p].copy()
        for k, a in enumerate(node.actions):
            nr = r.copy()
            nr[p] = r[p] * profile[node.index][:, k]
            walk(node.children[a], nr)

    walk(game.root, np.ones((2, game.n)))
    return reach
