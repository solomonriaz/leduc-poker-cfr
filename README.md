# leduc-poker-cfr

[![tests](https://github.com/solomonriaz/leduc-poker-cfr/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/leduc-poker-cfr/actions/workflows/tests.yml)

Six ways to compute a Nash equilibrium for Leduc hold'em, all written from
scratch and all scored by **exact exploitability**: how many chips per hand
a perfect opponent could win against the strategy. The solvers are four
full-width CFR variants, Monte Carlo CFR, and Deep CFR (neural networks in
place of regret tables).

Leduc is the standard small poker benchmark: 6 cards (J J Q Q K K), one
private card each, a public card after the first betting round, raises of
2 then 4 chips, and 936 information sets. That is small enough to compute
best responses exactly, so nothing here is estimated by playing games.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="CFR+ and DCFR get over 1,000 times closer to perfect play than CFR. Line chart: Chips per hand a perfect opponent could still win. Lower is better. Both axes are logarithmic.">
</picture>

## The engine

- **Public tree, vectorised over cards** (`src/game.py`, `src/solver.py`).
  A node is the betting history plus the board card. Regrets, strategies
  and values are arrays over private cards, so one pass over 186 public
  nodes updates all 936 information sets. Card removal is exact.
- **Exact best response.** At the best responder's nodes the max is taken
  per information set (per card), which is valid because each player sees
  only their own card. Exploitability is half the sum of both players'
  best-response gains (OpenSpiel's convention).
- **Checked four ways** (`tests/test_solver.py`):
  - Kuhn poker reaches its known game value of −1/18.
  - Uniform play in Kuhn is exploitable by exactly 11/24.
  - The engine finds the published information-set counts: 12 for Kuhn,
    936 for Leduc.
  - On a random Leduc strategy, the vectorised best response matches a
    separate, deliberately naive implementation to 1e−9. That version
    re-implements the rules and builds information sets explicitly.

From `metrics.json`, the DCFR solution after 10,000 iterations has
exploitability 6.1×10⁻⁶ and gives the first player −0.0856 chips per hand,
the known value of Leduc. Uniform random play is exploitable by 2.37.

## Results

From `metrics.json`, written by `python experiment.py`. Exploitability is
in chips per hand (the ante is 1 chip).

### Full-width CFR: the average strategy

| Iterations | CFR | Linear CFR | CFR+ | DCFR |
|---:|---:|---:|---:|---:|
| 10 | 0.927 | 0.721 | **0.610** | 0.779 |
| 100 | 0.173 | 0.0345 | 0.0134 | **0.00776** |
| 1,000 | 0.0398 | 0.00611 | 0.000240 | **0.000152** |
| 10,000 | 0.0100 | 0.000895 | 7.25×10⁻⁶ | **6.07×10⁻⁶** |

- **DCFR (α=1.5, β=0, γ=2) is fastest from 30 iterations on.** At 10,000
  iterations it is 1,650× less exploitable than vanilla CFR, and CFR+
  1,380×.
- **Linear CFR trails CFR+ by over 100×.** It weights iterations like
  CFR+ but keeps negative regrets, and in Leduc those slow it down.
  Brown & Sandholm (2019) recommend it for games with very costly
  mistakes, which Leduc mostly is not.
- **Only the average converges for vanilla CFR.** Its current strategy is
  still exploitable by 1.03 after 10,000 iterations. CFR+'s current
  strategy gets to 0.0031 and DCFR's to 0.0054, so with those two the last
  iterate is usable on its own.

### Sampling and neural networks at equal samples

External-sampling MCCFR does one sampled traversal per player per
iteration. Deep CFR uses the same traversals, so the two are compared at
100,000 traversals per player.

| Method | Exploitability after 100k traversals/player |
|---|---:|
| ES-MCCFR, tabular (3 seeds) | 0.075 (0.067–0.082) |
| ES-MCCFR, linear weighting (3 seeds) | 0.078 (0.070–0.086) |
| Deep CFR, policy network (2 seeds) | 0.178, 0.170 |
| Deep CFR, exact average of its iterates (2 seeds) | 0.183, 0.137 |

- **The neural version is about twice as exploitable as the table at the
  same sample count.** The table is exact for 936 information sets. The
  networks (3 hidden layers of 64) must generalise across them from noisy
  sampled regrets, and in a game this small that costs more than it saves.
- **The final distillation step is not the bottleneck.** Deep CFR's last
  stage trains a policy network to imitate the average strategy. Because
  Leduc is small, that average can also be computed exactly (as in Single
  Deep CFR, Steinberger 2019). The trained network is as good as the exact
  average (0.178 vs 0.183 for seed 0) or slightly worse (0.170 vs 0.137
  for seed 1). The error comes from the advantage networks.
- **Deep CFR's per-iteration strategies are erratic.** Their
  exploitability jumps between 0.6 and 2.4 from one iteration to the next.
  Each one comes from a network retrained from scratch on a noisy buffer,
  and only averaging over iterations smooths that out.
- **Head to head against the DCFR solution,** averaged over both seats and
  computed exactly over all deals, Deep CFR's policy loses 0.042 and 0.036
  chips per hand.

Linear weighting does not help Monte Carlo CFR by 100,000 iterations. It
is ahead at 10,000 (0.230 vs 0.305), but the sampling noise dominates
later.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q               # ~20 s
python experiment.py    # writes metrics.json; about 75 min on an M4 CPU
```

## Limitations

- **Wall-clock times are not a fair speed comparison.** The full-width
  solvers are vectorised NumPy, the sampling ones are Python loops, and
  the run shared the CPU with other jobs. Compare iterations and
  traversals, not seconds; `metrics.json` records the seconds anyway.
- **Deep CFR was not tuned.** One configuration (100 iterations, 1,000
  traversals per player each, 750 training steps per network) was run
  with 2 seeds. Bigger networks, more training or more traversals would
  likely narrow the gap. The claim is only about equal sample counts at
  this size.
- **Exactness is what makes this possible.** In a game the size of
  hold'em, exploitability can only be estimated (for example with local
  best response). The ranking of methods there may differ.

## License

MIT, for the code in this repository.
