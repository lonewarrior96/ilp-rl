"""Generate LaTeX tables + figure copies for the manuscript from
results/summary.json. Run after run_experiments.py."""

import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
TABLES = os.path.join(HERE, "paper", "tables")
FIGS = os.path.join(HERE, "paper", "figs")
os.makedirs(TABLES, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

ENVS = ["Maze5x5", "Maze10x10", "Maze15x15", "KeyDoor"]
AGENTS = ["ILP(RL)", "TabularMB", "Q-learning", "Dyna-Q", "DQN"]

FIG_FILES = [
    "learning_Maze5x5.png", "learning_Maze10x10.png",
    "learning_Maze15x15.png", "learning_KeyDoor.png",
    "learning_StochasticGrid.png", "prediction_accuracy.png",
    "exploration_ablation.png", "transfer.png",
    "learning_MiniGrid_DoorKey-5x5.png", "learning_MiniGrid_DoorKey-8x8.png",
    "learning_MiniGrid_MultiRoom-N2-S4.png",
    "learning_MiniGrid_MultiRoom-N4-S5.png",
]


def fmt(mean, std, prec=1):
    return f"${mean:.{prec}f} \\pm {std:.{prec}f}$"


def is_censored(conv_pair, episodes):
    """All seeds hit the episode budget without converging."""
    mean, std = conv_pair
    return abs(mean - episodes) < 1e-9 and std < 1e-9


def main():
    with open(os.path.join(RESULTS, "summary.json")) as f:
        s = json.load(f)
    episodes = s.get("episodes", 100)
    seeds = s.get("seeds", 30)

    # ------------------------------------------------ learning table
    lines = [
        "\\begin{table}[t]", "\\centering\\small",
        f"\\caption{{Convergence in episodes and environment interactions "
        f"(steps), and final return (mean $\\pm$ std over {seeds} seeds, "
        f"{episodes} episodes). Runs that never solve the task are "
        f"right-censored at the episode budget; cells where \\emph{{every}} "
        f"seed is censored are marked n.c.\\ (not converged) rather than "
        f"reported as means.}}",
        "\\label{tab:learning}",
        "\\begin{tabular}{ll" + "c" * len(AGENTS) + "}",
        "\\toprule",
        "Env.\\ & Metric & " + " & ".join(AGENTS) + "\\\\",
        "\\midrule",
    ]
    for env in ENVS:
        if env not in s:
            continue
        conv = s[env]["convergence"]
        cst = s[env].get("convergence_steps", {})
        fin = s[env]["final_reward"]

        def cell(agent, metric):
            if is_censored(conv[agent], episodes):
                return "n.c."
            if metric == "eps":
                return fmt(*conv[agent])
            if metric == "steps":
                return fmt(*cst[agent], prec=0)
            return fmt(*fin[agent])

        lines.append(f"{env} & Episodes & "
                     + " & ".join(cell(a, "eps") for a in AGENTS) + "\\\\")
        if cst:
            lines.append(" & Steps & "
                         + " & ".join(cell(a, "steps") for a in AGENTS)
                         + "\\\\")
        lines.append(" & Final return & "
                     + " & ".join(fmt(*fin[a]) for a in AGENTS) + "\\\\")
        if env != ENVS[-1]:
            lines.append("\\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(TABLES, "learning.tex"), "w") as f:
        f.write("\n".join(lines))

    # --------------------------------------------------- stats table
    lines = [
        "\\begin{table}[t]", "\\centering\\small",
        "\\caption{Statistics. Primary: Wilcoxon signed-rank on "
        "steps-to-convergence (medians shown; Holm-adjusted). Secondary: "
        "paired t-tests on whole-run mean return with paired Cohen's $d$. "
        "Where a baseline never converged in any seed, its "
        "steps-to-convergence is right-censored at the budget for every "
        "seed; the Wilcoxon test on censored values remains valid as a "
        "lower bound on the true difference, but effect sizes are not "
        "reported (marked n.c.) since the censored variance is "
        "degenerate. All comparisons are ILP(RL) vs.\\ the named "
        "baseline.}",
        "\\label{tab:stats}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{Wilcoxon (steps)} & "
        "\\multicolumn{2}{c}{t-test (AUC)}\\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
        "Env.\\ & Baseline & med.\\ ILP / base & $p_{\\mathrm{adj}}$ & sig.\\ & "
        "$p_{\\mathrm{adj}}$ & $d$\\\\",
        "\\midrule",
    ]
    for env in ENVS:
        if env not in s or "stats" not in s[env]:
            continue
        conv = s[env]["convergence"]
        w_by = {r["comparison"]: r for r in s[env].get("wilcoxon_steps", [])}
        for row in s[env]["stats"]:
            comp = row["comparison"]
            name = comp.replace("ILP(RL) vs ", "")
            w = w_by.get(comp)

            def pstr(p):
                return f"{p:.4f}" if p >= 1e-4 else "$<10^{-4}$"

            censored = is_censored(conv[name], episodes)
            if w:
                med = f"{w['median_ref']:.0f} / {w['median_other']:.0f}"
                if censored:
                    med += "$^{\\dagger}$"
                wp = pstr(w["p_adjusted"])
                sig = "yes" if w["p_adjusted"] < 0.05 else "no"
            else:
                med, wp, sig = "--", "--", "--"
            dstr = "n.c." if censored else f"{row['cohens_d']:.2f}"
            pastr = "n.c." if censored else pstr(row["p_adjusted"])
            lines.append(
                f"{env} & {name} & {med} & {wp} & {sig} & "
                f"{pastr} & {dstr}\\\\")
        if env != ENVS[-1]:
            lines.append("\\addlinespace")
    lines += ["\\bottomrule",
              "\\multicolumn{7}{l}{\\footnotesize $^{\\dagger}$ censored: "
              "baseline never converged within the budget in any seed.}\\\\",
              "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(TABLES, "stats.tex"), "w") as f:
        f.write("\n".join(lines))

    # ------------------------------------------------ transfer table
    tr = s.get("transfer", {})
    lines = [
        "\\begin{table}[t]", "\\centering\\small",
        "\\caption{Transfer of the Maze5x5 hypothesis and example store "
        "(goal known to both agents; walls discovered on adjacency). "
        "Steps-to-convergence quantifies the wall-discovery cost. Mean "
        f"$\\pm$ std over {seeds} seeds.}}",
        "\\label{tab:transfer}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Episodes to conv.} & "
        "\\multicolumn{2}{c}{Steps to conv.} & "
        "\\multicolumn{2}{c}{Learner calls}\\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
        "Target & transfer & scratch & transfer & scratch & "
        "transfer & scratch\\\\",
        "\\midrule",
    ]
    for env, r in tr.items():
        sw = r.get("steps_with", (0, 0))
        swo = r.get("steps_without", (0, 0))
        lines.append(
            f"{env} & {fmt(*r['conv_with'])} & {fmt(*r['conv_without'])} & "
            f"{fmt(*sw, prec=0)} & {fmt(*swo, prec=0)} & "
            f"{fmt(*r['ilasp_with'])} & {fmt(*r['ilasp_without'])}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(TABLES, "transfer.tex"), "w") as f:
        f.write("\n".join(lines))

    # -------------------------------------------- exploration table
    ex = s.get("exploration_ablation", {})
    if ex:
        lines = [
            "\\begin{table}[t]", "\\centering\\small",
            "\\caption{Exploration ablation in Maze10x10: model-based "
            "frontier exploration vs.\\ uniform random exploration.}",
            "\\label{tab:exploration}",
            "\\begin{tabular}{lccc}",
            "\\toprule",
            "Strategy & Solved runs & Conv.\\ episode & Final return\\\\",
            "\\midrule",
        ]
        for mode, r in ex.items():
            conv_cell = "n.c." if r["solved_frac"] == 0 else fmt(*r["conv"])
            lines.append(
                f"{mode.capitalize()} & {r['solved_frac'] * 100:.0f}\\% & "
                f"{conv_cell} & {fmt(*r['final'])}\\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        with open(os.path.join(TABLES, "exploration.tex"), "w") as f:
            f.write("\n".join(lines))

    # ---------------------------------------------- accuracy table
    acc = s.get("prediction_accuracy", {})
    if acc:
        has_op = "OpLearn" in next(iter(acc.values()))
        lines = [
            "\\begin{table}[t]", "\\centering\\small",
            "\\caption{Prediction accuracy on \\emph{all} reachable "
            "$(s,a)$ pairs of Maze10x10 vs.\\ fraction of pairs "
            f"experienced (random exploration, {seeds} seeds). Tabular "
            "accuracy equals the fraction experienced \\emph{by "
            "construction} (memorisation is correct exactly on what it "
            "has seen), hence its near-zero variance; it is an identity, "
            "not an empirical finding. The STRIPS-style operator learner "
            "(positive preconditions only, no negation) generalises "
            "across states with identical positive local context but "
            "cannot express ``the target is free'' as a default.}",
            "\\label{tab:accuracy}",
            "\\begin{tabular}{l" + ("ccc" if has_op else "cc") + "}",
            "\\toprule",
            "Pairs experienced & ILP(RL) (NAF)"
            + (" & STRIPS-style ops" if has_op else "")
            + " & Tabular\\\\",
            "\\midrule",
        ]
        for frac, r in acc.items():
            i = r["ILP(RL)"]
            t = r["TabularMB"]
            row = (f"{frac.replace('pct', '')}\\% & "
                   f"${i[0] * 100:.1f} \\pm {i[1] * 100:.1f}$\\%")
            if has_op:
                o = r["OpLearn"]
                row += f" & ${o[0] * 100:.1f} \\pm {o[1] * 100:.1f}$\\%"
            row += f" & ${t[0] * 100:.1f} \\pm {t[1] * 100:.1f}$\\%\\\\"
            lines.append(row)
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        with open(os.path.join(TABLES, "accuracy.tex"), "w") as f:
            f.write("\n".join(lines))

    # ---------------------------------------------- stochastic table
    st = s.get("StochasticGrid", {})
    if st and "convergence" in st:
        agents = list(st["convergence"].keys())
        lines = [
            "\\begin{table}[t]", "\\centering\\small",
            "\\caption{StochasticGrid (Maze10x10 layout, 15\\% action "
            "noise; ILP(RL) uses majority-filtered examples). Convergence "
            "episode and final return; n.c.\\ = never converged within "
            "the budget in any seed.}",
            "\\label{tab:stochastic}",
            "\\begin{tabular}{l" + "c" * len(agents) + "}",
            "\\toprule",
            "Metric & " + " & ".join(agents) + "\\\\",
            "\\midrule",
        ]

        def scell(a):
            if is_censored(st["convergence"][a], episodes):
                return "n.c."
            return fmt(*st["convergence"][a])

        lines.append("Conv.\\ episode & "
                     + " & ".join(scell(a) for a in agents) + "\\\\")
        lines.append("Final return & "
                     + " & ".join(fmt(*st["final_reward"][a])
                                  for a in agents) + "\\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        with open(os.path.join(TABLES, "stochastic.tex"), "w") as f:
            f.write("\n".join(lines))

    # ------------------------------------------------ minigrid table
    mg = s.get("MiniGrid", {})
    if mg:
        agents = ["ILP(RL)", "TabularMB", "Q-learning"]
        lines = [
            "\\begin{table}[t]", "\\centering\\small",
            f"\\caption{{MiniGrid benchmarks ({seeds} seeds; layouts vary "
            "per seed). Convergence in episodes and environment "
            "interactions, and final return. Rewards use our $-1$/step, "
            "$+10$-at-goal convention, replacing MiniGrid's native "
            "discounted success bonus, so returns are comparable with "
            "the maze tables. Perception is a hand-coded symbolic "
            "abstraction (Section~\\ref{sec:minigrid}); the "
            "action-dynamics rules are learned.}",
            "\\label{tab:minigrid}",
            "\\begin{tabular}{ll" + "c" * len(agents) + "}",
            "\\toprule",
            "Environment & Metric & " + " & ".join(agents) + "\\\\",
            "\\midrule",
        ]
        for env, d in mg.items():
            lines.append(
                f"{env} & Episodes & "
                + " & ".join(fmt(*d['convergence'][a]) for a in agents)
                + "\\\\")
            lines.append(
                " & Steps & "
                + " & ".join(fmt(*d['convergence_steps'][a], prec=0)
                             for a in agents) + "\\\\")
            lines.append(
                " & Final return & "
                + " & ".join(fmt(*d['final_reward'][a]) for a in agents)
                + "\\\\")
            lines.append("\\addlinespace")
        lines.pop()
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        with open(os.path.join(TABLES, "minigrid.tex"), "w") as f:
            f.write("\n".join(lines))

    # ------------------------------------------------ runtime table
    rt_envs = [e for e in ENVS + ["StochasticGrid"]
               if e in s and "meta" in s[e]]
    if rt_envs:
        agents_rt = AGENTS
        lines = [
            "\\begin{table}[t]", "\\centering\\small",
            f"\\caption{{Mean wall-clock runtime per full "
            f"{episodes}-episode run (seconds; total over {seeds} seeds "
            "divided by seed count). Measured on the reproduction "
            "hardware; ILP(RL) includes all learner and ASP-solver "
            "calls.}",
            "\\label{tab:runtime}",
            "\\begin{tabular}{l" + "c" * len(agents_rt) + "}",
            "\\toprule",
            "Environment & " + " & ".join(agents_rt) + "\\\\",
            "\\midrule",
        ]
        for env in rt_envs:
            meta = s[env]["meta"]
            cells = []
            for a in agents_rt:
                if a in meta:
                    cells.append(f"{meta[a]['wall_s'] / seeds:.1f}")
                else:
                    cells.append("--")
            lines.append(f"{env} & " + " & ".join(cells) + "\\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        with open(os.path.join(TABLES, "runtime.tex"), "w") as f:
            f.write("\n".join(lines))

    # ------------------------------------------------------- figures
    copied = 0
    for name in FIG_FILES:
        src = os.path.join(RESULTS, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(FIGS, name))
            copied += 1
    print(f"Tables written to {TABLES}; {copied} figures copied to {FIGS}")


if __name__ == "__main__":
    main()
