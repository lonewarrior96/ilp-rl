"""Cycle-3 reruns: StochasticGrid (majority-vote TabularMB, hand-rolled
PPO, SB3 reference PPO) and MiniGrid (4 envs, new rule vocabulary + ASP
planning). Merges results into results/summary.json."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiments as rx

SEEDS, EPISODES = 30, 100


def main():
    path = os.path.join(rx.RESULTS, "summary.json")
    with open(path) as f:
        summary = json.load(f)

    summary["StochasticGrid"] = rx.stochastic_experiment(SEEDS, EPISODES)
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("merged StochasticGrid", flush=True)

    summary["MiniGrid"] = rx.minigrid_experiment(SEEDS, EPISODES)
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("merged MiniGrid", flush=True)
    print("CYCLE3 RERUNS DONE", flush=True)


if __name__ == "__main__":
    main()
