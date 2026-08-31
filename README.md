# ILP(RL) — Inductive Logic Programming + Reinforcement Learning

Implementation of the paper *"ILP(RL): Integrating Inductive Logic
Programming with Reinforcement Learning for Efficient and Transferable
Learning"* (Sanjith K, Vaishak AV, Vaibhav Dasarahalli Ashoka).

An agent explores deterministic grid mazes, induces **symbolic transition
rules** from its interaction data (ILASP-style inductive learning), and
plans shortest action sequences with **Answer Set Programming** (clingo).
Learned hypotheses are relational, human-readable, and transfer across
environments.

See [ANALYSIS.md](ANALYSIS.md) for a deep review of the paper draft,
including critical corrections.

## Layout

```
ilp_rl/
  envs.py           Grid environments: Maze5x5/10x10/15x15 (mandatory
                    teleport), KeyDoor, StochasticGrid (slip noise)
  hypothesis.py     Context-dependent examples + ILASP-semantics learner
                    (shortest consistent hypothesis over the mode-declared
                    rule space of normal logic programs with NAF)
  planner.py        Hypothesis -> time-indexed ASP program -> clingo solve
                    at the BFS-determined horizon over the belief-reachable
                    subgraph (BFS fallback if clingo missing)
  agent.py          ILP(RL) agent: model-based frontier exploration,
                    example generation, hypothesis revision, plan execution,
                    belief-based plan invalidation
  baselines.py      Tabular Q-learning, Dyna-Q, and TabularMB (exact
                    memorised-transition model + BFS planning)
  dqn.py            DQN baseline (pure NumPy: MLP [64,64], replay,
                    target network, Adam)
  stats.py          Paired t-tests, Wilcoxon signed-rank, Holm-Bonferroni,
                    paired Cohen's d
  ilasp_backend.py  Emits real ILASP v4 .las task files (verify with the
                    ILASP binary on Linux/macOS/WSL)
tests/test_smoke.py Environment solvability, rule recovery, plan optimality,
                    end-to-end convergence
run_experiments.py  Learning curves, steps-to-convergence stats, transfer,
                    exploration ablation, prediction-accuracy experiment,
                    stochastic evaluation
gen_tables.py       results/summary.json -> paper/tables/*.tex
paper/main.tex      Corrected manuscript (see CHANGES.md)
```

## Setup

```
pip install clingo numpy matplotlib
python tests/test_smoke.py
```

## Run

```
python run_experiments.py                 # full: 15 seeds x 100 episodes
python run_experiments.py --fast          # quick sanity: 5 seeds x 60 eps
python run_experiments.py --seeds 30      # paper setting
```

Outputs to `results/`: learning-curve and runtime PNGs per environment,
`transfer.png`, `summary.json`, and `maze5x5_task.las` (a genuine ILASP v4
task file generated from interaction data).

## What the agent learns (Maze5x5, from random exploration)

```
state_after(C2) :- state_before(C), action(right), adjacent(right,C,C2),
                   not wall(C2), not locked_door(C2), not link_start(C2).
state_after(C)  :- state_before(C), action(right), adjacent(right,C,C2),
                   wall(C2).
... (same pair for up/down/left)
```

In Maze15x15 it additionally induces a teleport rule
(`state_after(C3) :- ..., link(C2,C3)`), and in KeyDoor a door-blocking rule
plus the `has_key` fluent rule — matching the paper's Section 4.9
qualitative claims (with corrected syntax; see ANALYSIS.md, item M1/C4).

## Headline reproduction results (fast run; full 30-seed numbers in results/)

- **Steps to convergence, Maze10x10**: ILP(RL) ~295 vs Q-learning ~10,700,
  Dyna-Q ~3,460, DQN >15,000 (never within budget). TabularMB ~500 —
  model-basedness, not symbols, drives within-env speed, as the paper now
  concedes openly.
- **Generalisation (the symbolic win)**: prediction accuracy on all
  reachable (s,a) pairs at ~10% experienced — ILP(RL) 100% vs tabular
  memorisation 10.5%.
- **Transfer learner calls**: A→B 0, A→C 1 (teleport rule), A→KeyDoor ~1.6
  (door + key rules), vs ~9 from scratch.
- **Exploration ablation**: uniform random exploration (the draft's
  Algorithm 1) solves 0% of Maze10x10 runs; model-based frontier
  exploration solves 100%.

## Design notes / deviations from the paper

- **Learner**: ILASP binary is Linux/macOS-only; the built-in learner
  implements the same task semantics (context-dependent positive examples
  with exclusions, shortest consistent hypothesis) over the finite
  mode-declared rule space, and `ilasp_backend.py` writes equivalent `.las`
  files so results can be verified against real ILASP.
- **Rewards**: the paper's reward spec (−1/step, +10 goal) makes its own
  reported reward values impossible (ANALYSIS.md C1). We keep the spec and
  report the *true* achievable returns.
- **Teleport semantics**: stepping *onto* a link-start cell relocates the
  agent to the destination (resolves the ambiguity flagged in ANALYSIS.md
  M8).
- **StochasticGrid**: crisp examples via majority vote over ≥5 samples of
  each (s,a) with a 0.7 confidence threshold — the implementable version of
  the paper's "probabilistic coverage" (ANALYSIS.md M7).
