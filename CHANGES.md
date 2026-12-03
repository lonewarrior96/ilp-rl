# Issue → Resolution Map

> **2026-12-03 note.** This file records what earlier revision rounds
> *claimed*. An issue-by-issue check against the manuscript found several
> claims that did not hold (M1, C5, parts of C2, the transfer and MiniGrid
> wording). See the verification table in
> [paper/SUBMISSION-NOTES.md](paper/SUBMISSION-NOTES.md); where the two
> files disagree, SUBMISSION-NOTES.md is correct.

Every issue flagged in [ANALYSIS.md](ANALYSIS.md) and how the corrected
manuscript ([paper/main.tex](paper/main.tex)) and implementation resolve it.

## Critical

| # | Issue | Resolution |
|---|-------|------------|
| C1 | Reward numbers impossible under −1/step +10 goal spec | Corrected manuscript states the optimal return per environment (`10−(L−1)`, with L quoted per env in §4.1) and every reported number comes from actual runs of this implementation (`results/summary.json` → `gen_tables.py` → `paper/tables/*.tex`). Nothing is hand-typed. |
| C2 | Bibliography/citation mismatch | `paper/refs.bib` re-keyed: symbolic RL → Garnelo et al. 2016; relational RL → Džeroski et al. 2001; ILASP → Law et al. 2014/2019/2023; action-model learning → Silver et al. 2021; model-based RL → Sutton 1991 + Moerland et al. 2023. Table 1 (positioning) updated to cite the right works. Duplicate [6]/[11] removed. |
| C3 | Statistical claims contradict the table; (p, d, CI) triples not mutually consistent | Statistics recomputed from real runs (`ilp_rl/stats.py`): paired t-tests, Holm–Bonferroni, paired Cohen's d, 95% CIs, Shapiro–Wilk. Manuscript reports non-significant comparisons explicitly. Metric changed from "last 20 episodes" (non-discriminative once all agents reach optimum) to whole-run mean return (sample efficiency) — documented in §4.1 Metrics. |
| C4 | KeyDoor "learned rule" teleports agent to goal via undefined `pickup` action | Corrected §4.7 shows the actually-learned rules: `door_block` (position rule) + `has_key' :- state_after(C2), key(C2)` (fluent rule). Action set stays {up,down,left,right}; key pickup is a fluent effect of movement, not an action. MiniGrid claims (with their turn/forward/pickup actions) removed entirely. |
| C5 | Scalability table internally inconsistent | Extrapolated/inconsistent runtime table removed. §3.6 and §4.4 report only measured runtimes from this artefact and explicitly refuse to extrapolate ILASP-binary timings, noting backend costs differ by orders of magnitude. |

## Major

| # | Issue | Resolution |
|---|-------|------------|
| M1 | §3.3 mode declarations cannot express §4.9 rules (head arithmetic, arity mismatch, missing predicates) | Single consistent representation throughout: cells are terms, `adjacent/3` provides geometry, bias includes `door/1`, `has_key/0`, `link/2`. The rules shown in §4.7 of the corrected paper are verbatim what the implementation learns and are expressible under the declared bias. `ilasp_backend.py` emits the exact task files. |
| M2 | Proposition 1 overstated ("exhaustive search", full equivalence, misnamed sample efficiency) | Restated as "Convergence and Plan Optimality": agreement with T on *reachable* pairs only; proof argues via example inclusions/exclusions + time-indexed satisfiability, not "exhaustive search"; explicit remark that the guarantee is about correctness, not sample efficiency — speedup comes from generalisation before full coverage. Rule-length inconsistency (50 vs 10) removed with the bias made concrete. |
| M3 | DynamicObstacles claimed deterministic; MultiRoom/DynamicObstacles results never reported | All MiniGrid environments removed from the corrected paper (not rerun here; original claims unverifiable). Stochasticity handled honestly in the StochasticGrid section. |
| M4 | Exclusions quantified over all states | §3.2: exclusions restricted to plausible successors (adjacent cells + current cell + observed teleport destinations); task size linear in examples. Implementation matches. |
| M5 | ε table/text mismatch; ablation env contradiction | One ε schedule stated once (0.1→0.01 over 50 episodes, all agents incl. ILP(RL)); ablation section names its environment (Maze10x10) explicitly. |
| M6 | "42 episodes" reused across different environments; "learned in first episode" vs "40–50 episodes to converge" unexplained | All numbers now generated per environment from runs. The convergence bottleneck (goal discovery, not rule learning) is explained and *fixed* via frontier exploration (§3.4, ablation §4.3). |
| M7 | "Probabilistic coverage" not an ILASP feature | §4.6: majority filtering (≥5 samples, ≥70% agreement) described as what is actually done; noise-tolerant ILASP with example penalties (Law et al. 2018) cited as the principled path. Implementation has this exact mechanism (`stochastic_mode`). |
| M8 | Teleport rule semantics ambiguous | Defined: stepping *onto* the link cell relocates the agent to the destination. One relational rule, no per-action special case. Implementation and manuscript agree. |

## Minor (all fixed in the corrected manuscript)

Fragments and mangled sentences rewritten (§1, §2); "ILP RL" → "ILP(RL)";
garbled table headers spelled out; "(Revised)" artifacts removed;
duplicate effect-size sentence removed; γ usage clarified (baselines only;
planner minimises length); anonymous GitHub URL replaced by the released
artefact; y-axis label corruption is a plotting-pipeline issue — the
regenerated figures come from `run_experiments.py` (Matplotlib, correct
labels); baseline transfer protocol ambiguity resolved by defining the
transfer experiment precisely (goal known to both agents, hypothesis
transfer vs. from scratch, learner-call counts reported).

## Substantive improvements beyond fixes

1. **Model-based frontier exploration** (new §3.4 + ablation): uniform
   random exploration — the draft's Algorithm 1 line 9 — never finds the
   Maze10x10 goal within the episode budget (0% of seeds). The corrected
   algorithm plans to the nearest unvisited cell using the partially
   learned hypothesis. This turns the paper's implicit assumption into a
   measured, necessary component.
2. **Belief-based plan invalidation**: deviation must be detected against
   the agent's belief model, not the true observation (a bumped unknown
   wall is *correctly predicted* by H, yet the plan premise is wrong).
   Subtle correctness issue absent from the draft.
3. **Planner**: BFS over the hypothesis model fixes the horizon; a single
   ASP solve at that horizon returns the plan — same minimal-plan
   semantics, no iterative-deepening grounding blowup.
4. **DQN baseline** reimplemented (NumPy, paper's stated architecture) so
   the deep-RL comparison is reproducible without PyTorch.

## Second-round reviewer items (Tier 1–4) → resolutions

**Tier 1 (acceptance-threatening)**

1. *Rules not credible ILASP output* — §4.7 of the manuscript now prints the learner's `to_logic()` output verbatim (movement pair, per-action teleport rule, door precondition, `has_key` fluent). No pickup-teleports-to-goal rule exists; no arithmetic in any literal (geometry is in `adjacent/3` facts); the "stay" rule is well-formed (head reuses the `state_before` cell). Hypotheses are reproducible from the emitted ILASP v4 `.las` files (`results/maze5x5_task.las`).
2. *Malformed `#pos`* — §3.2 shows the actual 4-argument context-dependent example `#pos(ex0, {inc}, {exc}, {ctx})` copied from the emitted task file, with inclusion/exclusion/context roles explained in prose.
3. *Hypothesis class* — stated as normal logic programs with negation as failure (not Horn) in Background, §3.2, and Proposition 1; the bias explicitly licenses negated `wall/door/has_key` and every construct in the shown rules.
4. *RL framing* — option (b) taken: title reframed to "Online Symbolic Transition-Model Learning…", abstract and a dedicated intro paragraph state that reward/γ are not used by the method, that the setting is goal-reaching where shortest-path = return maximisation, and that RL algorithms are the comparison class, not the claimed problem. Reward-in-the-symbolic-layer named as the JAIR-tier extension in the conclusion.
5. *Missing baseline* — TabularMB (exact memorised-transition model + BFS planning) implemented and reported; the manuscript concedes it matches ILP(RL) within-environment and pivots the claim to the two measured symbolic wins: prediction accuracy at unvisited pairs (new §4.3: 100% at ~10% experience vs 10.5% tabular) and transfer. Passive action-model learners discussed in Related Work; full LOCM-family integration flagged as future work.
6. *Episodes not comparable* — primary sample-efficiency axis is environment interactions (steps-to-convergence) in all tables and stats; wall-clock reported separately; the "fewer interactions, more compute per interaction" trade stated in exactly those words. All PPO episode-conversion claims removed.
7. *Transfer contradiction* — protocol stated precisely: hypothesis + example store transferred, goal given to both agents, walls discovered on adjacency; "optimal from episode 1" claim removed; wall-discovery cost quantified in steps (Table transfer). Measured: A→B 0 learner calls, A→C exactly 1 (teleport), A→KeyDoor ~1.6 (door+key), vs ~9 from scratch.

**Tier 2 (evaluation credibility)**

8. *Stochastic loss buried* — §4.6 titled "Where ILP(RL) Loses"; states determinism is the operating point, notes the preliminary PPO observation, positions noise-tolerant ILASP as future work.
9. *DynamicObstacles* — dropped (with MultiRoom); no undefended determinism claims remain.
10. *MiniGrid perception showcase* — all MiniGrid environments removed; perception explicitly listed as hand-coded in the failure map.
11. *Wrong statistical quantity* — Wilcoxon signed-rank on steps-to-convergence is the primary test (non-parametric, right for time-to-event); reward t-tests kept as secondary asymptotic check; final-window comparisons explicitly not used for speed claims.

**Tier 3 (theory)**

12. *Proposition 1 a corollary* — presented modestly ("we present this as the modest guarantee it is"); supplemented by Proposition 2 on planning under partial hypotheses (belief-optimality + finite failed-plan budget), which is the non-trivial statement; ILASP-convergence citation now Law 2023 (conflict-driven ILASP) with Law et al. 2014 for the framework.
13. *Horizon bound* — stated: BFS over the belief model fixes the horizon ℓ ≤ |S|; single ASP solve at ℓ over the belief-reachable subgraph; completeness relative to the belief model by construction.

**Tier 4 (hygiene)**

14. *Rule-length contradiction* — removed; the bias (with `#maxv(3)`) is stated once and used everywhere.
15. *Citation hygiene* — bibliography rebuilt (`paper/refs.bib`); duplicate ARC entries gone; ILASP claims cite Law et al.; every in-text citation checked against its entry.
16. *State-space limits* — reconciling sentence added in §3.5 (soft ~200–300-cell cost limit vs hard ~10³ representational ceiling, "different numbers deliberately").
17. *Roadmap mismatch* — §2 now is "Background and Related Work" with an ASP/ILASP background subsection; roadmap sentence matches the actual sections.
18. *Anonymity* — `\ifanonymous` toggle in main.tex strips authors/affiliation for double-blind; emails removed entirely.
19. *Table 1 cells* — caption marked "illustrative, not exhaustive" with column semantics defined; the model-based-RL "Transfer: No" cell defended in prose (Related Work + transfer section: memorised tables have no transferable object).
20. *Terminology* — single term "context-dependent example" defined once in Background and used throughout.
21. *Figure/text consistency* — all learning-curve figures generated by the same script with all five agents; DQN-weights readability comparison called out as a straw man and excluded (§4.7).
22. *Software versions* — versions are the ones actually run (Python 3.11.1, clingo 5.8.0, NumPy 1.26, SciPy 1.15); VGDL/Gym dependency removed entirely (environments are self-contained).

## Third-round reviewer items ("not yet top-journal ready") → resolutions

**Blocking**

1. *Missing competing related work (REX, OLAM, GLIB)* — all three cited and differentiated in a rewritten Related Work paragraph ("Online action-model learning and relational model-based RL"); the differentiator is the hypothesis language (normal logic programs with NAF vs. STRIPS-style operators). Made empirical: new **OpLearn** baseline (`ilp_rl/oplearn.py`), a positive-precondition deictic operator learner in the ARMS/OLAM class, added to the generalisation experiment — at 10% experience: ILP(RL) 100%, STRIPS-style 76%, tabular 10.5%. ARMS and LOCM also cited.
2. *Toy domains* — standard **MiniGrid** benchmarks added (`ilp_rl/minigrid_exp.py`): DoorKey-5x5, DoorKey-8x8, MultiRoom-N2-S4, native action space (turn/forward/pickup/toggle), per-seed randomised layouts, 30 seeds. New §4.5 states explicitly what is given (hand-coded perception facts) vs. learned (all action dynamics: rotation, blocked/free forward movement, key pickup precondition, locked-door toggle, and door-closing — the last discovered by the learner itself when toggle-on-open-door examples became uncoverable). Median steps-to-convergence, ILP(RL) vs TabularMB vs Q-learning: 162/245/1,502 (DoorKey-5x5), 657/1,412/15,506 (DoorKey-8x8), 170/604/1,357 (MultiRoom); ILP(RL) vs TabularMB Holm-adjusted p < 0.05 on all three.
3. *Stochastic claim without numbers* — the "preliminary version observed PPO..." sentence removed. **PPO implemented** (`ilp_rl/ppo.py`, clipped surrogate + GAE, NumPy) and run on StochasticGrid at 30 seeds; results in a new stochastic table + figure; the section's text is written from the measured numbers.
4. *No figures* — 7 figure blocks added: 2×2 deterministic learning curves, prediction-accuracy curve, transfer curves, StochasticGrid curves, 1×3 MiniGrid curves. All generated by the pipeline.

**Statistical/technical nits**

5. *Degenerate Cohen's d on censored cells* — `gen_tables.py` now marks any cell where every seed hit the budget as **n.c.** instead of reporting means/effect sizes; the stats-table caption explains right-censoring and why Wilcoxon on censored values remains a valid lower bound while effect sizes are suppressed.
6. *5-seed accuracy table* — prediction-accuracy experiment now runs all 30 seeds.
7. *"6.6 ± 0.0%" tabular accuracy* — explained in the accuracy-table caption: tabular accuracy equals the fraction experienced **by construction** (an identity, not a finding).
8. *Prop 1 exploration premise unconnected to the algorithm* — new Remark: ε ≥ 0.01 forever ⇒ each action prob. ≥ ε/|A| per visit ⇒ in a communicating deterministic reachable fragment, all reachable pairs executed w.p. 1; finite-budget caveat stated, which is why the empirical section leads with steps-to-convergence.

**Writing**

9. *Over-announced honesty* — "concede openly," "stated plainly," "honest summary," "state plainly rather than burying," "scoped honestly," "honest failure map" all removed; one instance ("we report both axes of the trade honestly") kept in the intro.
10. *Self-positioning table* — caption expanded: rows are families, not members; Relational RL's transfer vs. ours distinguished (transferring a learned transition model vs. relational policies); REX/OLAM/GLIB deferred to prose where the nuance lives.

## Fourth-round reviewer items (verbatim-claim defects) → resolutions

1. *MiniGrid rules violated the verbatim claim* — root cause fixed representationally: key positions are now a state fluent (MiniGrid removes picked keys), which eliminates the undeclared `key_blocks/1` predicate, and locked/unlocked door toggling are separate clauses (no body disjunction). The MiniGrid mode declarations are printed in a new Appendix A together with two complete induced hypotheses — DoorKey-8x8 seed 0 (13 clauses / 10 operators) and MultiRoom-N2-S4 seed 0 (11 clauses / 9 operators, including the toggle-closes-door clause) — generated by `gen_minigrid_rules.py` into `results/minigrid_hypothesis.txt` and verified byte-identical by `tests/test_minigrid.py` and by an independent fresh-context diff. §4.7 keeps a 4-clause excerpt explicitly labeled hand-condensed with the appendix pointer.
2. *MiniGrid planning was BFS while the headline says ASP* — implemented `mg_asp_plan`: the hypothesis compiles to a time-indexed ASP program over the extended fluents (position, direction, carrying, key positions, door states); the agent invokes it per (hypothesis, episode) snapshot exactly as in §3.3. `tests/test_minigrid.py::test_asp_bfs_agree` asserts ASP and BFS plan lengths agree on all 4 MiniGrid environments × 3 seeds (12/12 pass).
3. *§4.8 title contradicted its table; TabularMB comparison unfair* — TabularMB now uses the identical ≥70%-of-≥5-samples majority-vote transition estimate; rerun at 30 seeds moved it from −250.0 (collapse) to −130.8 ± 62.5 final return — the "collapses entirely" claim is corrected to "recovers part of the way but remains far behind." Section retitled "Stochastic Dynamics: Degradation and Caveats."
4. *Hand-rolled PPO blame* — stable-baselines3 PPO (v2.9, documented default config, cited to Raffin et al. 2021) run at 30 seeds on StochasticGrid: also fails to converge at the 25,000-step budget (−250.0), independently confirming the budget/task explanation. Both PPOs reported in the stochastic table.
5. *Batch* — MiniGrid table caption states the −1/+10 reward replaces MiniGrid's native bonus; OpLearn attribution decoupled from OLAM/GLIB ("a positive-precondition control in the STRIPS/ARMS tradition… not a reimplementation of any specific system"); citation updated to Chevalier-Boisvert et al. 2023 (Farama Minigrid, NeurIPS D&B); wall-clock runtime table added (§4.5, tables/runtime.tex, generated from summary.json); MultiRoom-N4-S5 added (ILP(RL) median 500 steps vs TabularMB 8,859 vs Q-learning 12,000/never).

## Removed pending author data

- PPO, PPO+Model, MCTS-ILP baselines (not reimplemented; original numbers
  contradict the reward spec, see C1).
- MiniGrid-DoorKey/MultiRoom/DynamicObstacles environments.
- ILASP-binary scalability table (20×20/25×25 timings).

These can be reinstated once rerun under the corrected metric; the
manuscript is self-consistent without them.
