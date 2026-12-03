# ILP(RL): Inductive Logic Programming + Reinforcement Learning

![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
[![Tests](https://github.com/lonewarrior96/ilp-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/lonewarrior96/ilp-rl/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An RL agent that learns human-readable symbolic rules of its world and plans
with them, instead of memorising a value table.

![Demo: the agent trains on a 15x15 maze in 20 episodes, prints the logic rules it learned (including the teleport rule), and draws the 31-step plan clingo finds with them](docs/demo.gif)

This is the reference implementation of the paper *"ILP(RL): Integrating
Inductive Logic Programming with Reinforcement Learning for Efficient and
Transferable Learning"* (Sanjith K, Vaishak AV, Vaibhav Dasarahalli Ashoka).

The agent explores grid mazes, induces **symbolic transition rules** from
its own interaction data (ILASP-style inductive learning), and plans
shortest action sequences with **Answer Set Programming** (clingo). The
learned rules are relational, so they generalise to states the agent has
not visited and transfer to new environments.

## Quick start

```
git clone https://github.com/lonewarrior96/ilp-rl.git
cd ilp-rl
pip install clingo numpy scipy matplotlib minigrid pytest
pytest tests                          # 8 tests, about a minute on a laptop
python run_experiments.py --fast      # quick run: 5 seeds x 60 episodes
```

## Results

From `results/summary.json`, produced by `python run_experiments.py --seeds 30`
(30 seeds x 100 episodes; mean over seeds).

| Experiment | ILP(RL) | Baselines |
|---|---|---|
| Steps to convergence, Maze10x10 | **238** | TabularMB 468, Dyna-Q 3,494, Q-learning 12,977, DQN did not converge in 100 episodes |
| Prediction accuracy on all reachable (s,a) pairs after seeing 10% of them, Maze10x10 | **99.7%** | Operator learning 76.7%, tabular model 10.5% |
| Learner calls after transferring a hypothesis learned in Maze5x5 | Maze10x10 0.1, Maze15x15 1.1, KeyDoor 1.6 | From scratch: 8.0, 9.0, 9.2 |
| Exploration ablation, Maze10x10: runs solved | **100%** with model-based frontier exploration | 0% with uniform random exploration |

Within one environment, a tabular model-based agent with BFS planning is
also fast, so most of the within-environment speed comes from planning with a
model. The symbolic part pays off in generalisation (prediction accuracy) and
transfer (few or no new learner calls). Per-environment tables, statistics
(paired t-tests, Wilcoxon, Holm-Bonferroni) and plots are in `results/` and
`paper/tables/`.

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
  oplearn.py        Operator-learning baseline for the prediction-accuracy
                    experiment
  ppo.py, sb3_ppo.py PPO baselines (NumPy, and Stable-Baselines3 if installed)
  minigrid_exp.py   Symbolic adapter + agents for MiniGrid DoorKey and
                    MultiRoom
tests/test_smoke.py Environment solvability, rule recovery, plan optimality,
                    end-to-end convergence
tests/test_minigrid.py MiniGrid: agent solves DoorKey/MultiRoom, ASP and BFS
                    plans agree
run_experiments.py  Learning curves, steps-to-convergence stats, transfer,
                    exploration ablation, prediction-accuracy experiment,
                    stochastic evaluation
gen_tables.py       results/summary.json -> paper/tables/*.tex
paper/main.tex      Manuscript source; tables come from gen_tables.py
```

## Setup

```
pip install clingo numpy scipy matplotlib   # core
pip install minigrid                        # MiniGrid experiments and tests
pip install stable-baselines3               # optional PPO-SB3 baseline
pytest tests
```

If clingo is missing, the planner falls back to BFS.

## Run

```
python run_experiments.py                 # full: 15 seeds x 100 episodes
python run_experiments.py --fast          # quick sanity: 5 seeds x 60 eps
python run_experiments.py --seeds 30      # paper setting
python gen_tables.py                      # results/summary.json -> paper/tables/*.tex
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
qualitative claims.

## Design notes

- **Learner**: ILASP binary is Linux/macOS-only; the built-in learner
  implements the same task semantics (context-dependent positive examples
  with exclusions, shortest consistent hypothesis) over the finite
  mode-declared rule space, and `ilasp_backend.py` writes equivalent `.las`
  files so results can be verified against real ILASP.
- **Rewards**: −1 per step and +10 at the goal, as specified in the paper.
  The best possible return is `10 − (L − 1)` for a shortest path of length
  `L`, so long mazes have negative optimal returns.
- **Teleport semantics**: stepping *onto* a link-start cell relocates the
  agent to the destination.
- **StochasticGrid**: crisp examples via majority vote over ≥5 samples of
  each (s,a) with a 0.7 confidence threshold.

## Notes

- [ANALYSIS.md](ANALYSIS.md) and [CHANGES.md](CHANGES.md): implementation
  notes and differences from the paper draft.

## License

MIT. See [LICENSE](LICENSE).
