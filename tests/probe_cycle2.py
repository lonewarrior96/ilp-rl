"""Validation probe for revision-cycle-2 components: PPO, MiniGrid
experiment, OpLearn accuracy curve. Does not write summary.json."""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ilp_rl.envs import make_env
from ilp_rl.ppo import PPOAgent


def main():
    # PPO sanity on deterministic Maze5x5 (should improve) + StochasticGrid
    for name, eps in [("Maze5x5", 60), ("StochasticGrid", 60)]:
        env = make_env(name, seed=0)
        t0 = time.perf_counter()
        agent = PPOAgent(env, seed=0)
        r, _ = agent.run(eps)
        print(f"PPO {name}: {time.perf_counter()-t0:.1f}s, "
              f"first-5 {sum(r[:5])/5:.1f} -> last-5 {sum(r[-5:])/5:.1f}",
              flush=True)

    import run_experiments as rx
    out = rx.minigrid_experiment(seeds=2, episodes=30)
    print("minigrid keys:", list(out.keys()), flush=True)
    acc = rx.prediction_accuracy_experiment(seeds=2)
    print("accuracy keys:", list(acc.keys()), flush=True)
    print("CYCLE2 PROBE OK", flush=True)


if __name__ == "__main__":
    main()
