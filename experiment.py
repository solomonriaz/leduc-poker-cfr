"""Solving Leduc poker: full-width CFR variants, Monte Carlo CFR and Deep CFR,
all measured by exact exploitability.

    python experiment.py            # writes metrics.json, ~1 h on an M4 CPU

Every number in the README comes from metrics.json.
"""
import json
import pathlib
import sys
import time

import numpy as np
import torch

from src.deep_cfr import DeepCFR
from src.game import KUHN, LEDUC, Game
from src.sampling import ExternalSampling
from src.solver import (Solver, best_response_value, expected_value, exploitability,
                        uniform_strategy)

ROOT = pathlib.Path(__file__).resolve().parent
FULL_ITERS = 10_000
CHECKPOINTS = [10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
MC_ITERS = 100_000
MC_SEEDS = (0, 1, 2)
DEEP = dict(iterations=100, traversals=1_000, train_steps=750, batch=1024, hidden=64)
DEEP_SEEDS = (0, 1)


def log(*a):
    print(*a, flush=True)


def full_width(game):
    out = {}
    for variant in ("cfr", "cfr+", "linear", "dcfr"):
        s, curve, start = Solver(game, variant), [], time.time()
        for it in range(1, FULL_ITERS + 1):
            s.iterate()
            if it in CHECKPOINTS:
                curve.append({"iteration": it, "seconds": round(time.time() - start, 2),
                              "exploitability": exploitability(game, s.average_strategy()),
                              "current_exploitability": exploitability(game, s.current_strategy())})
                log(variant, curve[-1])
        out[variant] = {"curve": curve, "game_value": expected_value(game, s.average_strategy())}
        if variant == "dcfr":
            reference = s.average_strategy()
    return out, reference


def monte_carlo(game):
    out = {}
    for linear in (False, True):
        name = "es-mccfr-linear" if linear else "es-mccfr"
        runs = []
        for seed in MC_SEEDS:
            s, curve, start = ExternalSampling(game, seed, linear=linear), [], time.time()
            for it in range(1, MC_ITERS + 1):
                s.iterate()
                if it in CHECKPOINTS:
                    curve.append({"iteration": it, "seconds": round(time.time() - start, 2),
                                  "nodes_touched": s.nodes_touched,
                                  "exploitability": exploitability(game, s.average_strategy())})
            log(name, seed, curve[-1])
            runs.append(curve)
        out[name] = {"runs": runs}
    return out


def deep(game, reference):
    torch.set_num_threads(2)
    out = []
    for seed in DEEP_SEEDS:
        cfg = DEEP
        d, curve, start = DeepCFR(game, traversals=cfg["traversals"], train_steps=cfg["train_steps"],
                                  batch=cfg["batch"], hidden=cfg["hidden"], seed=seed), [], time.time()
        for it in range(1, cfg["iterations"] + 1):
            current = d.iterate()
            if it in (1, 3, 10, 30, 100) or it % 25 == 0:
                curve.append({"iteration": it, "traversals_per_player": it * cfg["traversals"],
                              "seconds": round(time.time() - start, 1),
                              "current_exploitability": exploitability(game, current),
                              "exact_average_exploitability": exploitability(game, d.average_strategy())})
                log("deep", seed, curve[-1])
        policy = d.policy_network(steps=4 * cfg["train_steps"])
        out.append({
            "seed": seed, "curve": curve,
            "policy_network_exploitability": exploitability(game, policy),
            "exact_average_exploitability": exploitability(game, d.average_strategy()),
            # Exact expected winnings per hand against the DCFR solution,
            # averaged over both seats (positive = Deep CFR wins).
            "vs_dcfr_chips_per_hand": head_to_head(game, policy, reference),
            "seconds": round(time.time() - start, 1),
        })
        log("deep final", {k: v for k, v in out[-1].items() if k != "curve"})
    return out


def head_to_head(game, a, b):
    """Average over seats of a's expected winnings against b."""
    as_p0 = [a[d.index] if d.player == 0 else b[d.index] for d in game.decisions]
    as_p1 = [b[d.index] if d.player == 0 else a[d.index] for d in game.decisions]
    return (expected_value(game, as_p0) - expected_value(game, as_p1)) / 2


def main():
    np.random.seed(0)
    leduc, kuhn = Game(LEDUC), Game(KUHN)
    metrics = {
        "leduc": {"information_sets": leduc.infosets, "public_decision_nodes": len(leduc.decisions),
                  "uniform_exploitability": exploitability(leduc, uniform_strategy(leduc))},
        "kuhn": {"information_sets": kuhn.infosets,
                 "uniform_exploitability": exploitability(kuhn, uniform_strategy(kuhn))},
    }
    metrics["full_width"], reference = full_width(leduc)
    metrics["reference"] = {
        "solver": "dcfr", "iterations": FULL_ITERS,
        "exploitability": exploitability(leduc, reference),
        "game_value_player0": expected_value(leduc, reference),
        "best_response_values": [best_response_value(leduc, reference, p) for p in (0, 1)],
    }
    metrics["monte_carlo"] = monte_carlo(leduc)
    metrics["deep_cfr"] = {"config": DEEP, "runs": deep(leduc, reference)}
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
