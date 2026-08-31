# Deep Analysis and Corrections: "ILP(RL): Integrating Inductive Logic Programming with Reinforcement Learning"

Analysis of the submitted draft (23 pp.). Issues are grouped by severity.
**Critical** = would draw reviewer rejection / factual impossibility.
**Major** = internal inconsistency or technical imprecision.
**Minor** = style, grammar, presentation.

---

## 1. Critical issues

### C1. Reward numbers are arithmetically impossible
Section 4.1 defines the reward as **−1 per step and +10 at the goal**. Under
this scheme the best possible episodic return in Maze5x5 is
`10 − (L−1)` where `L` is the shortest-path length. Our reimplementation
measures L = 8 for a 5×5 winding maze, so the optimal return is **≈ +3, not
9.8**. Yet:
- Table 5 reports "Final reward 9.8 ± 0.3" for Full ILP(RL) in Maze5x5 —
  this implies a path of ~1 step, which is impossible in a "winding" maze.
- Figures 3 and 7 show curves plateauing near 10.
- The PPO convergence criterion "moving average reward exceeds **8.0**" in
  Maze10x10 is unattainable: with a ≥ 40-step shortest path the optimal
  return is ≈ **−29**.

**Fix:** either report *success rate / steps-to-goal*, or change the reward
spec (e.g., `+10` terminal only, no step penalty, or normalized return), and
recompute every number in Tables 3–5 and all figures. As written, every
quantitative result is inconsistent with the stated MDP.

### C2. Bibliography does not match in-text citations
Numbered citations point at the wrong works throughout:
- [2] is cited as "symbolic RL with pre-defined knowledge" but the entry is
  *Cropper et al., ILP at 30*.
- [3] is cited as neuro-symbolic RL; the entry is a *critical review of ILP
  for explainable AI*.
- [4] is cited both for "opaque model-based RL" (§2) **and** for "ILASP
  convergence" (proof of Prop. 1); the entry is *Law, Conflict-driven ILP* —
  right area for the proof, wrong for model-based RL.
- [6] is cited as relational RL (Džeroski et al. is actually [18]); the
  entry is *program synthesis for ARC*.
- [11] is a near-duplicate of [6] (same title, different venue).
- Table 1 inherits all of these mislabels.

**Fix:** re-key the bibliography. The correct anchors already exist in the
list: symbolic RL → [17] (Garnelo et al.), relational RL → [18] (Džeroski
et al.), ILASP → [15]/[16] (Law et al.), action-model learning → [21]
(Silver et al.).

### C3. Statistical claims contradict the reported table
§4.4 states "All comparisons showed medium to large effect sizes (d > 0.5)"
— but Table 3 lists MCTS-ILP with **d = 0.43**. The closing sentence "All
adjusted comparisons except … MCTS-ILP yield p < 0.05" ignores **Dyna-Q,
adjusted p = 0.054**, which is also non-significant. Additionally, a paired
t-test with n = 30 and d = 0.82 implies t ≈ 4.5 and p ≈ 10⁻⁴, not the
reported p = 0.003 — the (p, d, CI) triples are not mutually consistent.

**Fix:** recompute p, d, and CIs from the same raw data; state plainly that
ILP(RL) vs Dyna-Q and vs MCTS-ILP are *not* significant after correction.

### C4. The KeyDoor "learned rule" is wrong and uses an undefined action
§4.9 shows:
```
state_after(goal_x, goal_y) :- state_before(key_x, key_y), action(pickup).
```
This says *executing `pickup` on the key square teleports the agent to the
goal* — clearly not the environment dynamics. Moreover `pickup` is not in
the action set A = {up, down, left, right} defined in §3.1, and MiniGrid's
actual actions (turn/forward/pickup/toggle) are never reconciled with A.

**Fix:** the rule should assert the *fluent*, e.g.
`has_key' :- state_after(C), key(C).` (our implementation learns exactly
this), and the action-set mismatch between §3.1 and the MiniGrid/KeyDoor
experiments must be resolved.

### C5. Scalability numbers are internally inconsistent
Table 4: 15×15 → 12.5 calls × 95.4 s ≈ 20 min of ILASP time, yet total
runtime "3.85 h"; 20×20 → 21.3 × 312 s ≈ 1.85 h of ILASP time, yet total
runtime "4.20 h". Total runtime grows by only 9% while per-call time grows
3.3× and call count 1.7× — the columns cannot all be right.

**Fix:** recompute the table; state what "total runtime" includes.

---

## 2. Major issues

### M1. §3.3 language bias cannot express the §4.9 rules
The mode declarations in §3.3 allow bodies over `adjacent/3`,
`state_before/1`, `action/1`, `wall/1` with `#modeb(1, …)` (one occurrence
each), and `state_after(var(cell))` heads. But the "learned rules" in §4.9:
- use arithmetic in the head (`state_after(X+1,Y)`) — not valid
  ASP/ILASP syntax and not derivable from the declared modes;
- use two-argument `state_after(X,Y)` while the mode declares one `cell`
  variable;
- never use `adjacent/3`, which the bias insists on;
- the teleport and door rules use predicates (`teleport_link/4`, `door/2`,
  `has_key/0`) absent from the declared bias.

**Fix:** present one consistent representation. Either cells are terms
(`c(X,Y)` + `adjacent(A,C,C2)` facts — what our implementation uses) or
coordinate pairs with explicit arithmetic via body literals. Update either
§3.3 or §4.9 so the shown rules are actually in the declared search space.

### M2. Proposition 1 is overstated
- "the ASP planner … performs exhaustive search over action sequences up to
  the diameter of the state space" — this is exponential and is *not* what
  ASP solvers do; the correctness argument should appeal to the
  time-indexed encoding + optimization statement, not "exhaustive search".
- Logical equivalence to T requires *every* (s,a) pair to be observed —
  under that premise tabular methods also converge, so the proposition
  says nothing about *sample efficiency* despite its name
  ("Sample-Efficient Convergence"). What actually gives the speedup is
  that H typically equals T *restricted to reachable states* after a small
  number of examples because the rules generalize; state that, or rename.
- The proof needs H to be correct only on *reachable* states for planning
  optimality; full equivalence is unnecessary and unachievable for
  unreachable configurations.
- k (max rule length) inconsistencies: §3.3 says "increase the maximum
  rule length to 50", §4.7.6 says default k = 10 and that k = 50 is 2.4×
  slower and much worse. Pick one default.

### M3. Determinism claim vs. MiniGrid-DynamicObstacles
§4.1 includes *DynamicObstacles* "testing robustness to dynamic elements
while maintaining deterministic transition rules". With moving obstacles
the transition function over the defined state (position, walls, key) is
**not** deterministic/Markov — this violates Assumption 1 exactly like
StochasticGrid does. Also, results for MultiRoom and DynamicObstacles are
announced but never reported.

**Fix:** either report those results with an explicit treatment of
obstacle-state in S, or drop the two environments from §4.1.

### M4. Negative-example construction is glossed over
§3.3 writes exclusions as `{state_after(s'') | s'' ≠ s'}` — quantified over
*all* states, which is quadratic and unnecessary. In practice (and in our
implementation) exclusions are restricted to the *plausible* successors:
the four adjacent cells, the current cell, and teleport destinations.
Saying so also makes the ILASP task size linear in examples.

### M5. Table/text contradictions on ε and ablation environment
- Table 2 lists constant ε = 0.1 for both agents; §4.1 text says ε decays
  0.1 → 0.01 over 50 episodes for *all* agents.
- §4.7 preamble: "All ablation experiments use the **Maze5x5**
  environment" — §4.7.2 then varies ε "in **Maze10x10**" and discusses a
  teleport rule that only exists in Maze15x15.

### M6. Convergence-episode double-use
§4.3 attributes "42 episodes" to ILP(RL) in **Maze10x10** (PPO comparison)
while Table 5/§4.7 use "42.1 ± 3.5" as the **Maze5x5** default. Same number
for different environments suggests copy-paste; also §4.3 says Maze5x5
converges in 40–50 episodes while §4.8 claims rules are learned "often
within the first episode" — if H is learned in episode 1 and the goal is
known (Assumption 3), convergence should take a handful of episodes, not
40+. Clarify what limits convergence (goal discovery? ε floor?).

### M7. StochasticGrid method is not ILASP-native
"Context-dependent partial examples with a confidence threshold … predicts
the observed outcome with probability ≥ 0.7" — ILASP has no probabilistic
coverage semantics. What is actually implementable (and what we did) is:
sample each (s,a) ≥ 5 times, take the majority outcome as a crisp example
(discard if majority < 70%). Describe it that way, or cite/use a
noise-tolerant ILASP variant (example penalties) explicitly.

### M8. Teleport rule semantics ambiguity
The shown rule fires when the agent is *on* the link start and moves
(`action(up)` only?) — what happens for the other three actions is
unspecified, and how the agent ever stands on the start cell without being
teleported onto it is unclear. Cleaner semantics (used in our
implementation): *stepping onto* the link-start cell relocates the agent to
the destination; the rule then needs no per-action special case beyond the
move itself.

---

## 3. Minor issues

1. §1 fragment: "As they are not suitable for settings where every
   exchange incurs cost or urgency." → attach to previous sentence.
2. §2: "Learning that refers to techniques that enable the transfer of
   information…" — mangled topic sentence (should be "*Transfer learning*
   refers to…").
3. §2: "A unique characterisation of ILP RL, which combines…" — sentence
   fragment; also the only place it is spelled "ILP RL" instead of
   "ILP(RL)".
4. §2: "In ILP systems, Symbolic rules are learnt" — capitalization.
5. §2: "Using ILP to sequential decision-making problems" → "Applying ILP
   to…".
6. Table 3 headers garbled: "Orl. p-V", "Adjt. p V", "Envt.", "Comp." —
   spell out.
7. Table 5 column "Trf. episodes"; Table 4 "T. runtime (h)", "Avg. call T
   (s)" — spell out.
8. Figure 3/5/7 y-axis label renders reversed ("draweR") — export problem
   in the plotting/PDF pipeline.
9. "https://github.com/anonymous/ILP-RL" — replace before submission, and
   the repo must exist (this implementation can seed it).
10. §3.1: γ ∈ [0,1) but Q-learning table uses γ = 0.9 — fine, but ILP(RL)
    itself never uses γ; say explicitly that ILP(RL) ignores γ because
    planning minimizes plan length.
11. Section numbering: "3.1.1 Theoretical Guarantee (Revised)" — "(Revised)"
    is a revision artifact; remove. Same for unnumbered "Proposition"
    environment ("[Sample-Efficient Convergence] Let M = …" renders the
    proposition title inside the body).
12. Duplicate sentence: effect-size reporting appears twice in §4.4
    (last two sentences).
13. Ablation Table 5 lists "PPO (no symbolic)" transfer episodes as "−−"
    but §4.6 claims Q-learning took "30+" episodes on KeyDoor transfer —
    baselines' transfer protocol is never defined (transfer *what*? Q-table
    reuse? weights?).
14. Abstract says "learning of explicit symbolic transition rules … has not
    been extensively explored" *and* "other forms of inductive learning
    have been explored" — tighten to avoid seeming to both claim and
    disclaim novelty.

---

## 4. What holds up

- The core architecture (Fig. 1, Algorithm 1) is sound and implementable —
  our reimplementation reproduces the qualitative claims:
  - The exact 8-rule movement hypothesis of §4.9 (4 × move, 4 × wall-block)
    is recovered from random-walk examples, and equals T on all reachable
    (s,a) (Proposition 1's conclusion, restricted to reachable states).
  - ASP planning returns provably shortest plans (matches BFS length).
  - Transfer works as described: A→B needs **zero** new learner calls;
    A→C learns the teleport rule from a handful of examples; A→KeyDoor
    adds `door_block` + `key_pickup` rules and converges far faster than
    from scratch.
  - Q-learning/Dyna-Q need multiples of ILP(RL)'s episodes on the same
    mazes.
- Table 1's positioning against related work is fair, once citations are
  re-keyed (C2).
- The scalability *narrative* (exponential ILASP cost in grid size) is
  plausible; only the specific numbers need re-measurement (C5).

## 5. Reproduction results (this repository)

See `results/` after running `python run_experiments.py`. Headline numbers
from our implementation (deterministic replication of the pipeline, native
ILASP-semantics learner + clingo ASP planner) are in `results/summary.json`
and the README.
