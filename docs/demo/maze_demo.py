"""Terminal demo used for docs/demo.gif (recorded with docs/demo/demo.tape).

Trains the ILP(RL) agent on a maze (default Maze15x15, which has a teleport), prints the symbolic rules it learned,
and draws the plan clingo finds with those rules on the grid.

    python docs/demo/maze_demo.py [--env Maze15x15] [--episodes 20] [--seed 0]
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ilp_rl.agent import ILPRLAgent  # noqa: E402
from ilp_rl.envs import DELTA, make_env  # noqa: E402
from ilp_rl.planner import HAVE_CLINGO, SymbolicPlanner  # noqa: E402

DIM, BOLD, GREEN, CYAN, YELLOW, MAGENTA, RESET = (
    "\033[90m", "\033[1m", "\033[32m", "\033[36m", "\033[33m", "\033[35m", "\033[0m")


def wrap_rule(rule, width=92):
    """Break a long rule between body literals so it fits a narrow terminal."""
    head, body = rule.split(" :- ")
    lits, depth, cur = [], 0, ""
    for ch in body:
        depth += ch == "("
        depth -= ch == ")"
        if ch == "," and depth == 0:
            lits.append(cur.strip() + ",")
            cur = ""
        else:
            cur += ch
    lits.append(cur.strip())
    lines, line = [], head + " :-"
    for lit in lits:
        if len(line) + 1 + len(lit) > width:
            lines.append(line)
            line = "      "
        line += " " + lit
    lines.append(line)
    return "\n".join(lines)


def draw(env, plan):
    path, s = {}, env.reset()
    for a in plan:
        s2 = env.true_transition(s, a)
        if s2.pos != (s.x + DELTA[a][0], s.y + DELTA[a][1]):
            path[(s.x + DELTA[a][0], s.y + DELTA[a][1])] = "T"   # stepped on a link
        path.setdefault(s2.pos, "*")
        s = s2
    rows = []
    for y in range(env.height):
        row = ""
        for x in range(env.width):
            p = (x, y)
            if p in env.walls:
                row += DIM + "██" + RESET
            elif p == env.start:
                row += BOLD + CYAN + "S " + RESET
            elif p == env.goal:
                row += BOLD + GREEN + "G " + RESET
            elif p in env.links:
                row += BOLD + MAGENTA + "T " + RESET
            elif p in env.links.values():
                row += BOLD + MAGENTA + "t " + RESET
            elif p in path:
                row += BOLD + YELLOW + "● " + RESET
            else:
                row += "  "
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="Maze15x15")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env = make_env(args.env, seed=args.seed)
    agent = ILPRLAgent(env, seed=args.seed)
    t0 = time.perf_counter()
    _, steps = agent.run(episodes=args.episodes)
    print(f"{BOLD}{args.env}{RESET}: {args.episodes} episodes in "
          f"{time.perf_counter() - t0:.1f}s, steps per episode:")
    print("  " + " ".join(str(n) for n in steps))

    print(f"\n{BOLD}Learned rules{RESET} (ASP, induced from the agent's own transitions):")
    for rule in agent.h.to_logic().splitlines():
        print(wrap_rule(rule))

    planner = SymbolicPlanner(use_asp=True)
    plan = planner.plan(agent.h, agent.facts, env.reset(), agent.goal_known,
                        agent._observe_from_facts)
    how = "clingo" if HAVE_CLINGO else "BFS fallback"
    print(f"\n{BOLD}Plan{RESET} ({how}, {len(plan)} steps; T = teleport link to t):")
    for row in draw(env, plan):
        print("  " + row)


if __name__ == "__main__":
    main()
