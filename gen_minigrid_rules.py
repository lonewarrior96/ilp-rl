"""Dump the MiniGrid language bias and the verbatim induced hypothesis
for the documented seed, for inclusion in the paper appendix.

    python gen_minigrid_rules.py

Writes results/minigrid_hypothesis.txt. The paper's appendix listing must
be byte-identical to the hypothesis block of this file (the test in
tests/test_minigrid.py regenerates and compares).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ilp_rl.minigrid_exp import (MiniGridSymbolic, MGILPAgent,
                                 MG_MODE_DECLARATIONS)

DOC_SEED = 0
DOC_ENVS = ["MiniGrid-DoorKey-8x8-v0", "MiniGrid-MultiRoom-N2-S4-v0"]
DOC_EPISODES = 30
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "results", "minigrid_hypothesis.txt")


def induce(env_id=DOC_ENVS[0], seed=DOC_SEED, episodes=DOC_EPISODES):
    env = MiniGridSymbolic(env_id, seed=seed)
    agent = MGILPAgent(env, seed=seed)
    agent.run(episodes)
    return agent


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("==== MODE DECLARATIONS ====\n")
        f.write(MG_MODE_DECLARATIONS)
        for env_id in DOC_ENVS:
            agent = induce(env_id)
            h = agent.h
            text = (f"% Induced hypothesis: {env_id}, seed {DOC_SEED}, "
                    f"{DOC_EPISODES} episodes, "
                    f"{agent.learner.calls} learner calls\n"
                    f"% {h.clause_count()} clauses / {len(h.rules)} "
                    f"operators\n" + h.to_logic() + "\n")
            f.write(f"\n==== HYPOTHESIS {env_id} ====\n")
            f.write(text)
            print(f"---- {env_id} ----")
            print(text)
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
