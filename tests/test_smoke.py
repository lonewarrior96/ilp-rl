"""Smoke tests: environments solvable, learner induces correct rules,
ASP planner returns shortest plans, full agent converges."""

import sys
import os
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ilp_rl.envs import make_env, ACTIONS, State
from ilp_rl.hypothesis import ILPLearner
from ilp_rl.planner import SymbolicPlanner, HAVE_CLINGO
from ilp_rl.agent import ILPRLAgent
from ilp_rl.baselines import QLearningAgent


def true_shortest(env):
    q = deque([(State(*env.start), 0)])
    seen = {State(*env.start)}
    while q:
        s, d = q.popleft()
        if s.pos == env.goal:
            return d
        for a in ACTIONS:
            s2 = env.true_transition(s, a)
            if s2 not in seen:
                seen.add(s2)
                q.append((s2, d + 1))
    return None


def test_envs_solvable():
    for name in ["Maze5x5", "Maze10x10", "Maze15x15", "KeyDoor"]:
        env = make_env(name)
        d = true_shortest(env)
        assert d is not None, f"{name} unsolvable"
        print(f"  {name}: shortest path = {d} steps")


def test_learner_maze():
    env = make_env("Maze5x5")
    learner = ILPLearner()
    import random
    rng = random.Random(0)
    s = env.reset()
    for _ in range(300):
        a = rng.choice(ACTIONS)
        obs = env.observe_local(s)
        s2, _, done, _ = env.step(a)
        learner.add_example(s, a, s2, obs)
        s = env.reset() if done else s2
    h = learner.learn()
    assert h is not None, "no consistent hypothesis"
    print(f"  learned: {h}")
    # verify hypothesis == true transition on all reachable (s,a)
    for x in range(env.width):
        for y in range(env.height):
            if (x, y) in env.walls:
                continue
            st = State(x, y)
            for a in ACTIONS:
                pred = h.predict(st, a, env.observe_local(st))
                truth = env.true_transition(st, a)
                assert pred == truth, f"mismatch at {st} {a}: {pred} vs {truth}"
    print("  hypothesis == T on all reachable (s,a)  [Proposition 1]")


def test_asp_planner():
    assert HAVE_CLINGO, "clingo missing"
    env = make_env("Maze5x5")
    agent = ILPRLAgent(env, seed=0)
    # gather full knowledge first
    import random
    rng = random.Random(1)
    s = env.reset()
    for _ in range(400):
        obs = env.observe_local(s)
        agent._record_facts(obs)
        a = rng.choice(ACTIONS)
        s2, _, done, _ = env.step(a)
        agent._maybe_learn(s, a, s2, obs)
        s = env.reset() if done else s2
    plan = agent.planner.plan(agent.h, agent.facts, State(*env.start),
                              env.goal, agent._observe_from_facts)
    d = true_shortest(env)
    assert plan is not None, "no plan found"
    assert len(plan) == d, f"plan length {len(plan)} != shortest {d}"
    print(f"  ASP plan length {len(plan)} == BFS shortest {d}: {plan}")


def test_agent_converges():
    env = make_env("Maze5x5", seed=0)
    agent = ILPRLAgent(env, seed=0)
    rewards, _ = agent.run(episodes=30)
    late = sum(rewards[-5:]) / 5
    d = true_shortest(make_env("Maze5x5"))
    optimal = 10 - d  # -1 per step (+10 replaces the last -1... see note)
    print(f"  ILP(RL) mean reward last 5 eps: {late:.1f} "
          f"(optimal ~ {10 - (d - 1) - 1:.0f}), ILASP-style calls: "
          f"{agent.learner.calls}, ASP calls: {agent.planner.asp_calls}")
    assert late > 10 - d - 3, "did not converge near optimal"


def test_keydoor_agent():
    env = make_env("KeyDoor", seed=0)
    agent = ILPRLAgent(env, seed=0)
    rewards, _ = agent.run(episodes=40)
    late = sum(rewards[-5:]) / 5
    print(f"  KeyDoor mean reward last 5 eps: {late:.1f}, H = {agent.h}")
    assert agent.h is not None and agent.h.key_rule, "key rule not learned"


if __name__ == "__main__":
    for fn in [test_envs_solvable, test_learner_maze, test_asp_planner,
               test_agent_converges, test_keydoor_agent]:
        print(fn.__name__)
        fn()
    print("ALL OK")
