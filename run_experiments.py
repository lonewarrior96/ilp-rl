"""Experimental evaluation of ILP(RL) (Section 4 of the paper).

Experiments:
  1. Learning curves: ILP(RL) vs Q-learning vs Dyna-Q on Maze5x5, Maze10x10,
     Maze15x15 (teleport), KeyDoor.
  2. Runtime comparison (cumulative wall-clock per episode).
  3. Transfer learning:  A->B (Maze5x5 -> Maze10x10, same dynamics),
     A->C (-> Maze15x15, new teleport rule), A->KeyDoor (new key/door rules).
  4. StochasticGrid robustness (slip probability, majority-vote examples).

Usage:  python run_experiments.py [--seeds N] [--episodes N] [--fast]
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilp_rl.envs import make_env
from ilp_rl.agent import ILPRLAgent
from ilp_rl.baselines import QLearningAgent, DynaQAgent, TabularModelBasedAgent
from ilp_rl.dqn import DQNAgent
from ilp_rl.ppo import PPOAgent
from ilp_rl.ilasp_backend import write_task
from ilp_rl.stats import compare_all, compare_convergence

AGENTS = ["ILP(RL)", "TabularMB", "Q-learning", "Dyna-Q", "DQN"]
COLORS = {"ILP(RL)": "tab:blue", "TabularMB": "tab:purple",
          "Q-learning": "tab:orange", "Dyna-Q": "tab:green",
          "DQN": "tab:red", "PPO": "tab:brown", "PPO-SB3": "tab:pink"}

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)


def moving_average(x, w=5):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    out = np.convolve(x, np.ones(w) / w, mode="valid")
    return np.concatenate([x[:w - 1], out])


def run_agent(kind, env_name, seed, episodes, **kw):
    env = make_env(env_name, seed=seed)
    if kind == "ILP(RL)":
        agent = ILPRLAgent(env, seed=seed,
                           stochastic_mode=(env_name == "StochasticGrid"), **kw)
    elif kind == "Q-learning":
        agent = QLearningAgent(env, seed=seed, **kw)
    elif kind == "Dyna-Q":
        agent = DynaQAgent(env, seed=seed, **kw)
    elif kind == "DQN":
        agent = DQNAgent(env, seed=seed, **kw)
    elif kind == "TabularMB":
        agent = TabularModelBasedAgent(
            env, seed=seed,
            stochastic_mode=(env_name == "StochasticGrid"), **kw)
    elif kind == "PPO":
        agent = PPOAgent(env, seed=seed, **kw)
    elif kind == "PPO-SB3":
        from ilp_rl.sb3_ppo import SB3PPOAgent
        agent = SB3PPOAgent(env, seed=seed, **kw)
    else:
        raise ValueError(kind)
    rewards, steps = agent.run(episodes)
    return rewards, steps, agent


def learning_experiment(env_name, seeds, episodes, agents=None):
    print(f"\n=== Learning curves: {env_name} ===")
    data, meta = {}, {}
    for kind in (agents or AGENTS):
        all_r, all_t, all_s = [], [], []
        ilasp_calls, asp_calls = [], []
        t0 = time.perf_counter()
        for seed in range(seeds):
            rewards, steps, agent = run_agent(kind, env_name, seed, episodes)
            all_r.append(rewards)
            all_s.append(steps)
            all_t.append(np.cumsum(agent.episode_times))
            if kind == "ILP(RL)":
                ilasp_calls.append(agent.learner.calls)
                asp_calls.append(agent.planner.asp_calls)
        data[kind] = {"rewards": np.array(all_r), "cumtime": np.array(all_t),
                      "steps": np.array(all_s)}
        meta[kind] = {"wall_s": time.perf_counter() - t0}
        if kind == "ILP(RL)":
            meta[kind]["ilasp_calls"] = (float(np.mean(ilasp_calls)),
                                         float(np.std(ilasp_calls)))
            meta[kind]["asp_calls"] = (float(np.mean(asp_calls)),
                                       float(np.std(asp_calls)))
        mean_last = data[kind]["rewards"][:, -10:].mean()
        print(f"  {kind:11s} mean reward (last 10 eps) = {mean_last:6.2f}  "
              f"[{meta[kind]['wall_s']:.1f}s total]")
    return data, meta


def convergence_episode(rewards_2d, optimal=None):
    """First episode where the moving-average reward reaches 95% of the
    best observed performance and stays there. Runs that never achieve a
    successful episode count as never-converged (= total episodes)."""
    floor = float(np.min(rewards_2d))     # worst episode anywhere = failure
    out = []
    for run in rewards_2d:
        ma = moving_average(run, 5)
        best = np.max(ma)
        # a successful episode beats a fully-truncated one by >= +11 reward
        if np.max(run) < floor + 11:
            out.append(len(run))          # never solved the task
            continue
        thresh = best - 0.05 * (best - floor) - 0.5
        conv = len(run)
        for i in range(len(ma)):
            if np.all(ma[i:] >= thresh):
                conv = i
                break
        out.append(conv)
    return np.array(out)


def plot_learning(env_name, data, fname):
    plt.figure(figsize=(7, 4.5))
    colors = COLORS
    for kind, d in data.items():
        r = d["rewards"]
        ma = np.array([moving_average(run, 5) for run in r])
        m, s = ma.mean(0), ma.std(0)
        x = np.arange(len(m))
        plt.plot(x, m, label=kind, color=colors[kind])
        plt.fill_between(x, m - s, m + s, alpha=0.15, color=colors[kind])
    plt.xlabel("Episodes")
    plt.ylabel("Episodic reward (moving avg, w=5)")
    plt.title(f"Learning curves: {env_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()


def plot_runtime(env_name, data, fname):
    plt.figure(figsize=(7, 4.5))
    colors = COLORS
    for kind, d in data.items():
        t = d["cumtime"]
        m, s = t.mean(0), t.std(0)
        x = np.arange(len(m))
        plt.plot(x, m, label=kind, color=colors[kind])
        plt.fill_between(x, m - s, m + s, alpha=0.15, color=colors[kind])
    plt.xlabel("Episodes")
    plt.ylabel("Cumulative time (s)")
    plt.title(f"Cumulative runtime: {env_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()


def transfer_experiment(seeds, episodes):
    print("\n=== Transfer learning ===")
    results = {}

    # source hypotheses + example stores trained on Maze5x5
    source_hyps, source_exs = [], []
    for seed in range(seeds):
        _, _, agent = run_agent("ILP(RL)", "Maze5x5", seed, 40)
        source_hyps.append(agent.h)
        source_exs.append(list(agent.learner.examples))

    scenarios = [("Maze10x10", "A->B (same dynamics)"),
                 ("Maze15x15", "A->C (new teleport rule)"),
                 ("KeyDoor", "A->KeyDoor (new key/door rules)")]
    for env_name, label in scenarios:
        with_t, without_t = [], []
        steps_w, steps_wo = [], []
        calls_with, calls_without = [], []
        for seed in range(seeds):
            env = make_env(env_name, seed=seed)
            a1 = ILPRLAgent(env, seed=seed, initial_hypothesis=source_hyps[seed],
                            initial_examples=source_exs[seed],
                            known_goal=env.goal)
            r1, s1 = a1.run(episodes)
            with_t.append(r1)
            steps_w.append(s1)
            calls_with.append(a1.learner.calls)

            env2 = make_env(env_name, seed=seed)
            a2 = ILPRLAgent(env2, seed=seed, known_goal=env2.goal)
            r2, s2_ = a2.run(episodes)
            without_t.append(r2)
            steps_wo.append(s2_)
            calls_without.append(a2.learner.calls)
        with_t, without_t = np.array(with_t), np.array(without_t)
        steps_w, steps_wo = np.array(steps_w), np.array(steps_wo)
        c_w = convergence_episode(with_t)
        c_wo = convergence_episode(without_t)
        # environment interactions until convergence = wall-discovery cost
        cs_w = np.array([float(np.sum(sr[:max(1, ce)]))
                         for sr, ce in zip(steps_w, c_w)])
        cs_wo = np.array([float(np.sum(sr[:max(1, ce)]))
                          for sr, ce in zip(steps_wo, c_wo)])
        results[env_name] = {
            "with": with_t, "without": without_t,
            "conv_with": (float(c_w.mean()), float(c_w.std())),
            "conv_without": (float(c_wo.mean()), float(c_wo.std())),
            "steps_with": (float(cs_w.mean()), float(cs_w.std())),
            "steps_without": (float(cs_wo.mean()), float(cs_wo.std())),
            "ilasp_with": (float(np.mean(calls_with)), float(np.std(calls_with))),
            "ilasp_without": (float(np.mean(calls_without)),
                              float(np.std(calls_without))),
            "label": label,
        }
        print(f"  {label}")
        print(f"    convergence episode: transfer {c_w.mean():.1f}±{c_w.std():.1f}"
              f"  vs scratch {c_wo.mean():.1f}±{c_wo.std():.1f}")
        print(f"    env steps to conv.:  transfer {cs_w.mean():.0f}±{cs_w.std():.0f}"
              f"  vs scratch {cs_wo.mean():.0f}±{cs_wo.std():.0f}")
        print(f"    learner calls:       transfer {np.mean(calls_with):.1f}"
              f"  vs scratch {np.mean(calls_without):.1f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (env_name, res) in zip(axes, results.items()):
        for arr, lab, c in [(res["with"], "with transfer", "tab:blue"),
                            (res["without"], "from scratch", "tab:orange")]:
            ma = np.array([moving_average(r, 5) for r in arr])
            m, s = ma.mean(0), ma.std(0)
            x = np.arange(len(m))
            ax.plot(x, m, label=lab, color=c)
            ax.fill_between(x, m - s, m + s, alpha=0.15, color=c)
        ax.set_title(res["label"], fontsize=10)
        ax.set_xlabel("Episodes")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Episodic reward")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "transfer.png"), dpi=150)
    plt.close()
    return results


def stochastic_experiment(seeds, episodes):
    print("\n=== StochasticGrid (slip=0.15, majority-vote examples) ===")
    data, _ = learning_experiment("StochasticGrid", seeds, episodes,
                                  agents=AGENTS + ["PPO", "PPO-SB3"])
    plot_learning("StochasticGrid",
                  data, os.path.join(RESULTS, "learning_StochasticGrid.png"))
    conv = {k: convergence_episode(d["rewards"]) for k, d in data.items()}
    return {"convergence": {k: [float(v.mean()), float(v.std())]
                            for k, v in conv.items()},
            "final_reward": {k: [float(d["rewards"][:, -10:].mean()),
                                 float(d["rewards"][:, -10:].std())]
                             for k, d in data.items()}}


def prediction_accuracy_experiment(seeds, env_name="Maze10x10"):
    """Model accuracy over ALL reachable (s,a) pairs as a function of the
    fraction of pairs actually experienced. Three models on the same
    experience stream: the ILP hypothesis (normal LPs with NAF), a
    positive-precondition STRIPS-style operator learner (no negation),
    and tabular memorisation."""
    print(f"\n=== Prediction accuracy vs. experience ({env_name}) ===")
    import random as _random
    from ilp_rl.hypothesis import ILPLearner
    from ilp_rl.oplearn import OperatorLearner
    from ilp_rl.envs import State

    fractions = np.linspace(0.02, 0.6, 15)
    ilp_curves, tab_curves, op_curves = [], [], []
    for seed in range(seeds):
        env = make_env(env_name, seed=seed)
        # enumerate all reachable states
        reachable = set()
        stack = [State(*env.start)]
        while stack:
            s = stack.pop()
            if s in reachable:
                continue
            reachable.add(s)
            for a in ["up", "down", "left", "right"]:
                stack.append(env.true_transition(s, a))
        pairs = [(s, a) for s in reachable
                 for a in ["up", "down", "left", "right"]]
        total = len(pairs)

        rng = _random.Random(seed)
        learner = ILPLearner()
        oplearner = OperatorLearner()
        seen_pairs = set()
        model = {}
        ilp_acc, tab_acc, op_acc = [], [], []
        s = env.reset()
        fi = 0
        while fi < len(fractions):
            a = rng.choice(["up", "down", "left", "right"])
            obs = env.observe_local(s)
            s2 = env.true_transition(s, a)
            env.state = s2
            learner.add_example(s, a, s2, obs)
            oplearner.add_example(s, a, s2, obs)
            model[(s, a)] = s2
            seen_pairs.add((s, a))
            s = s2 if s2.pos != env.goal else env.reset()
            if len(seen_pairs) / total >= fractions[fi]:
                h = learner.learn()
                correct_ilp = correct_tab = correct_op = 0
                for (ps, pa) in pairs:
                    truth = env.true_transition(ps, pa)
                    pobs = env.observe_local(ps)
                    if h is not None:
                        if h.predict(ps, pa, pobs) == truth:
                            correct_ilp += 1
                    if oplearner.predict(ps, pa, pobs) == truth:
                        correct_op += 1
                    if model.get((ps, pa)) == truth:
                        correct_tab += 1
                ilp_acc.append(correct_ilp / total)
                tab_acc.append(correct_tab / total)
                op_acc.append(correct_op / total)
                fi += 1
        ilp_curves.append(ilp_acc)
        tab_curves.append(tab_acc)
        op_curves.append(op_acc)

    ilp_curves, tab_curves = np.array(ilp_curves), np.array(tab_curves)
    op_curves = np.array(op_curves)
    plt.figure(figsize=(6.5, 4.2))
    for arr, lab, c in [(ilp_curves, "ILP(RL) hypothesis (NAF)", "tab:blue"),
                        (op_curves, "STRIPS-style operators (no negation)",
                         "tab:green"),
                        (tab_curves, "Tabular memorisation", "tab:purple")]:
        m, sd = arr.mean(0), arr.std(0)
        plt.plot(fractions * 100, m, label=lab, color=c)
        plt.fill_between(fractions * 100, m - sd, m + sd, alpha=0.15, color=c)
    plt.xlabel("State-action pairs experienced (%)")
    plt.ylabel("Prediction accuracy on all reachable (s,a)")
    plt.title(f"Model generalisation: {env_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "prediction_accuracy.png"), dpi=150)
    plt.close()

    out = {}
    for target in [0.05, 0.10, 0.25, 0.50]:
        idx = int(np.argmin(np.abs(fractions - target)))
        out[f"{int(fractions[idx] * 100)}pct"] = {
            "ILP(RL)": [float(ilp_curves[:, idx].mean()),
                        float(ilp_curves[:, idx].std())],
            "OpLearn": [float(op_curves[:, idx].mean()),
                        float(op_curves[:, idx].std())],
            "TabularMB": [float(tab_curves[:, idx].mean()),
                          float(tab_curves[:, idx].std())],
        }
        print(f"  at ~{fractions[idx] * 100:.0f}% experienced: "
              f"ILP {ilp_curves[:, idx].mean() * 100:.1f}% vs "
              f"STRIPS-op {op_curves[:, idx].mean() * 100:.1f}% vs "
              f"tabular {tab_curves[:, idx].mean() * 100:.1f}%")
    return out


def exploration_ablation(seeds, episodes):
    """Random-walk exploration (paper's Algorithm 1) vs model-based frontier
    exploration (our correction) in Maze10x10."""
    print("\n=== Exploration ablation (Maze10x10) ===")
    out = {}
    for mode in ["frontier", "random"]:
        runs = []
        for seed in range(seeds):
            env = make_env("Maze10x10", seed=seed)
            agent = ILPRLAgent(env, seed=seed, explore=mode)
            r, _ = agent.run(episodes)
            runs.append(r)
        runs = np.array(runs)
        conv = convergence_episode(runs)
        solved = float(np.mean(runs.max(axis=1) > -240))
        out[mode] = {"conv": (float(conv.mean()), float(conv.std())),
                     "solved_frac": solved,
                     "final": (float(runs[:, -10:].mean()),
                               float(runs[:, -10:].std()))}
        print(f"  {mode:9s}: convergence {conv.mean():.1f}±{conv.std():.1f}, "
              f"solved {solved * 100:.0f}%, final reward {runs[:, -10:].mean():.1f}")
        arr = runs
        ma = np.array([moving_average(r, 5) for r in arr])
        m, s = ma.mean(0), ma.std(0)
        x = np.arange(len(m))
        c = "tab:blue" if mode == "frontier" else "tab:red"
        plt.plot(x, m, label=f"{mode} exploration", color=c)
        plt.fill_between(x, m - s, m + s, alpha=0.15, color=c)
    plt.xlabel("Episodes")
    plt.ylabel("Episodic reward (moving avg, w=5)")
    plt.title("ILP(RL) exploration strategy, Maze10x10")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "exploration_ablation.png"), dpi=150)
    plt.close()
    return out


def minigrid_experiment(seeds, episodes=100):
    """Standard MiniGrid benchmarks; per-seed layouts differ (MiniGrid
    randomises key/door/wall placement by seed), so results measure
    generality across layouts, not one handcrafted maze."""
    print("\n=== MiniGrid benchmarks ===")
    from ilp_rl.minigrid_exp import MiniGridSymbolic, MG_AGENTS, MG_ENVS
    out = {}
    for env_id in MG_ENVS:
        short = env_id.replace("MiniGrid-", "").replace("-v0", "")
        print(f"  {short}")
        env_data = {}
        for name, cls in MG_AGENTS.items():
            all_r, all_s = [], []
            t0 = time.perf_counter()
            for seed in range(seeds):
                env = MiniGridSymbolic(env_id, seed=seed)
                agent = cls(env, seed=seed)
                r, st = agent.run(episodes)
                all_r.append(r)
                all_s.append(st)
            all_r, all_s = np.array(all_r), np.array(all_s)
            conv = convergence_episode(all_r)
            conv_steps = np.array([float(np.sum(sr[:max(1, ce)]))
                                   for sr, ce in zip(all_s, conv)])
            env_data[name] = {
                "rewards": all_r, "conv": conv, "conv_steps": conv_steps}
            print(f"    {name:11s}: conv {conv.mean():.1f}±{conv.std():.1f} "
                  f"eps, {conv_steps.mean():.0f}±{conv_steps.std():.0f} steps, "
                  f"final {all_r[:, -10:].mean():.1f} "
                  f"[{time.perf_counter()-t0:.0f}s]")
        wt = compare_convergence(
            {k: v["conv_steps"] for k, v in env_data.items()})
        for row in wt:
            print(f"    [steps, Wilcoxon] {row['comparison']:24s} "
                  f"p_adj={row['p_adjusted']:.4f} "
                  f"median {row['median_ref']:.0f} vs {row['median_other']:.0f}")
        out[short] = {
            "convergence": {k: [float(v["conv"].mean()),
                                float(v["conv"].std())]
                            for k, v in env_data.items()},
            "convergence_steps": {k: [float(v["conv_steps"].mean()),
                                      float(v["conv_steps"].std())]
                                  for k, v in env_data.items()},
            "final_reward": {k: [float(v["rewards"][:, -10:].mean()),
                                 float(v["rewards"][:, -10:].std())]
                             for k, v in env_data.items()},
            "wilcoxon_steps": wt,
        }
        # learning-curve figure
        plt.figure(figsize=(6.5, 4.2))
        for name, v in env_data.items():
            ma = np.array([moving_average(r, 5) for r in v["rewards"]])
            m, sd = ma.mean(0), ma.std(0)
            x = np.arange(len(m))
            c = {"ILP(RL)": "tab:blue", "TabularMB": "tab:purple",
                 "Q-learning": "tab:orange"}[name]
            plt.plot(x, m, label=name, color=c)
            plt.fill_between(x, m - sd, m + sd, alpha=0.15, color=c)
        plt.xlabel("Episodes")
        plt.ylabel("Episodic reward (moving avg, w=5)")
        plt.title(f"MiniGrid: {short}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS, f"learning_MiniGrid_{short}.png"),
                    dpi=150)
        plt.close()
    return out


def dump_ilasp_task():
    """Write a real ILASP .las task file from Maze5x5 interaction data."""
    env = make_env("Maze5x5", seed=0)
    agent = ILPRLAgent(env, seed=0)
    agent.run(5)
    path = os.path.join(RESULTS, "maze5x5_task.las")
    write_task(agent.learner.examples[:40], path)
    print(f"\nILASP task file written: {path} "
          f"({len(agent.learner.examples[:40])} examples)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--fast", action="store_true",
                    help="5 seeds, 60 episodes, skip 15x15/stochastic")
    args = ap.parse_args()
    seeds, episodes = args.seeds, args.episodes
    envs = ["Maze5x5", "Maze10x10", "Maze15x15", "KeyDoor"]
    if args.fast:
        seeds, episodes = 5, 60
        envs = ["Maze5x5", "Maze10x10"]

    summary = {"seeds": seeds, "episodes": episodes}
    for env_name in envs:
        data, meta = learning_experiment(env_name, seeds, episodes)
        plot_learning(env_name, data,
                      os.path.join(RESULTS, f"learning_{env_name}.png"))
        plot_runtime(env_name, data,
                     os.path.join(RESULTS, f"runtime_{env_name}.png"))
        conv = {k: convergence_episode(d["rewards"]) for k, d in data.items()}
        # env interactions (steps) until convergence -- the common axis
        conv_steps = {}
        for k, d in data.items():
            cs = []
            for run_steps, ce in zip(d["steps"], conv[k]):
                cs.append(float(np.sum(run_steps[:max(1, ce)])))
            conv_steps[k] = np.array(cs)
        tests = compare_all({k: d["rewards"] for k, d in data.items()})
        wtests = compare_convergence({k: conv_steps[k] for k in data})
        summary[env_name] = {
            "convergence": {k: [float(v.mean()), float(v.std())]
                            for k, v in conv.items()},
            "convergence_steps": {k: [float(v.mean()), float(v.std())]
                                  for k, v in conv_steps.items()},
            "final_reward": {k: [float(d["rewards"][:, -10:].mean()),
                                 float(d["rewards"][:, -10:].std())]
                             for k, d in data.items()},
            "stats": [{kk: (list(vv) if isinstance(vv, tuple) else vv)
                       for kk, vv in row.items()} for row in tests],
            "wilcoxon_steps": wtests,
            "meta": meta,
        }
        for k, v in conv.items():
            print(f"    convergence {k:11s}: {v.mean():.1f} ± {v.std():.1f} eps, "
                  f"{conv_steps[k].mean():.0f} ± {conv_steps[k].std():.0f} steps")
        for row in wtests:
            print(f"    [steps, Wilcoxon] {row['comparison']:24s} "
                  f"p={row['p']:.4f} p_adj={row['p_adjusted']:.4f} "
                  f"median {row['median_ref']:.0f} vs {row['median_other']:.0f}")
        for row in tests:
            print(f"    [AUC, t-test]     {row['comparison']:24s} "
                  f"p={row['p']:.4f} p_adj={row['p_adjusted']:.4f} "
                  f"d={row['cohens_d']:.2f}")

    tr = transfer_experiment(seeds, episodes)
    summary["transfer"] = {k: {kk: vv for kk, vv in v.items()
                               if kk not in ("with", "without")}
                           for k, v in tr.items()}
    summary["exploration_ablation"] = exploration_ablation(seeds, episodes)
    summary["prediction_accuracy"] = prediction_accuracy_experiment(seeds)
    if not args.fast:
        summary["StochasticGrid"] = stochastic_experiment(seeds, episodes)
        summary["MiniGrid"] = minigrid_experiment(seeds, episodes)
    dump_ilasp_task()

    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nAll results in {RESULTS}")


if __name__ == "__main__":
    main()
