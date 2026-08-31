"""MiniGrid tests: adapter + ILP agent solve the benchmarks; ASP and BFS
plans agree in length; the dumped hypothesis is reproducible."""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ilp_rl.minigrid_exp import (MiniGridSymbolic, MGILPAgent, MG_ENVS,
                                 mg_asp_plan)


def test_agents_solve():
    for env_id in ["MiniGrid-DoorKey-5x5-v0", "MiniGrid-MultiRoom-N2-S4-v0"]:
        print(env_id)
        env = MiniGridSymbolic(env_id, seed=0)
        t0 = time.perf_counter()
        agent = MGILPAgent(env, seed=0)
        r, st = agent.run(30)
        late = sum(r[-5:]) / 5
        print(f"  ILP(RL): {time.perf_counter()-t0:.1f}s, last-5 reward "
              f"{late:.1f}, learner calls {agent.learner.calls}, "
              f"ASP calls {agent.asp_calls}")
        print(f"  H = {agent.h} ({agent.h.clause_count()} clauses)")
        assert late > -env.max_steps + 5, "did not learn to reach goal"


def test_asp_bfs_agree():
    """ASP plan length equals BFS plan length from the start state after
    training, across environments and seeds."""
    for env_id in MG_ENVS:
        for seed in [0, 1, 2]:
            env = MiniGridSymbolic(env_id, seed=seed)
            agent = MGILPAgent(env, seed=seed)
            agent.run(25)
            s = env.reset()
            bfs = agent._bfs(s)
            if bfs is None:
                continue
            asp = mg_asp_plan(agent.h, env, s, horizon=len(bfs))
            assert asp is not None, f"{env_id} seed {seed}: no ASP plan"
            assert len(asp) == len(bfs), \
                f"{env_id} seed {seed}: ASP {len(asp)} != BFS {len(bfs)}"
            print(f"  {env_id} seed {seed}: ASP == BFS == {len(bfs)} steps")


def test_hypothesis_dump_reproducible():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from gen_minigrid_rules import induce, OUT, DOC_ENVS
    with open(OUT, encoding="utf-8") as f:
        dumped = f.read()
    for env_id in DOC_ENVS:
        agent = induce(env_id)
        logic = agent.h.to_logic()
        block = dumped.split(f"==== HYPOTHESIS {env_id} ====\n")[1]
        block = block.split("\n==== HYPOTHESIS")[0]
        dumped_logic = "\n".join(
            l for l in block.splitlines() if not l.startswith("%")).strip()
        assert dumped_logic == logic.strip(), \
            f"dumped hypothesis for {env_id} differs from fresh induction"
        print(f"  {env_id}: dump reproducible, "
              f"{agent.h.clause_count()} clauses / "
              f"{len(agent.h.rules)} operators")


if __name__ == "__main__":
    for fn in [test_agents_solve, test_asp_bfs_agree,
               test_hypothesis_dump_reproducible]:
        print(fn.__name__)
        fn()
    print("MINIGRID OK")
