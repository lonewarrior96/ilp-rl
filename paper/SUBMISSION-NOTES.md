# ILP(RL) paper: submission notes (2026-12-03)

Branch `paper/complete-1203`. Build: `cd paper && tectonic main.tex`
(24 pages in the arXiv/article layout: about 19.5 of text, 3 of
references from page 20, 2 of appendix from page 23; 44 references cited; no undefined references or citations, no overfull boxes).
arXiv bundle: `sh paper/make_arxiv.sh` writes `paper/arxiv/` and
`paper/ilp-rl-arxiv.tar.gz`.

## 1. Read this first: what the code does, and what the old text said

Reading `ilp_rl/hypothesis.py` and `ilp_rl/minigrid_exp.py` against the
manuscript turned up three things that earlier review rounds missed. All
three are now stated in the paper. None of them is fixed by new
experiments; they are disclosed.

1. **The learner is a selector over hand-written rules, not an ILP
   search.** `ILPLearner.learn()` filters 20 fixed candidate clauses (5
   schemas x 4 actions; 12 schemas in MiniGrid) and greedily covers the
   examples. The candidate set contains the true dynamics. The old text
   said the learner "search[es] the same finite bias-defined rule space"
   and returns a "shortest consistent hypothesis".
2. **ILASP was never run.** The repo only *emits* `.las` files; there is
   no ILASP output anywhere and no ILASP binary in the workflow. The old
   text said "both backends produce the rules ... exactly as printed".
   ILASP could not print those rules: `locked_door/1`, `link_start/1` and
   the `has_key'` head are not in the emitted mode bias.
3. **MiniGrid is not a like-for-like comparison.** `MGILPAgent` is given
   the full map and the goal position from step one (`env.observe`,
   `env.goal`); `MGTabularMB` and `MGQLearning` have to find the goal.
   The old text did not say this.

Consequence: the paper is now framed as "online selection of relational
transition rules + ASP planning", with ILASP as the task format and as
future work. That is a weaker paper than the old abstract promised, and
an honest one. Section 6 below lists what would make it stronger.

## 2. What changed in this branch

- `paper/main.tex`: rewritten throughout. New abstract, scope paragraph,
  contributions, related work, learner description (Section 3.2),
  restated Proposition 1 and both proofs, metrics and statistics
  paragraphs, every results subsection, a Limitations section, conclusion,
  reproducibility statement. Self-positioning table removed (two of its
  rows mischaracterised the cited work).
- `paper/refs.bib`: 1 entry corrected (ILASP system paper), 2 fixed
  (year, entry type), 1 renamed (`law2018noisy`), 20 added. See Section 4.
- `gen_tables.py`: (a) writes `paper/tables/numbers.tex`, macros for every
  result quoted in the prose, so text numbers cannot drift from
  `results/summary.json`; (b) MiniGrid table now shows medians and
  Holm-adjusted Wilcoxon p, and marks all-censored cells n.c.; (c) table
  captions/headers aligned with the text (OpLearn); (d) floats use
  `[!htb]`.
- `paper/make_arxiv.sh`, `paper/arxiv/`: arXiv source bundle.
- `README.md`: paper title updated. `CHANGES.md`: pointer to this file.
- No experiment code changed. `results/summary.json` untouched.

## 3. CHANGES.md verification (claimed vs actually in main.tex before this branch)

| # | Claimed | Was it true? | Now |
|---|---|---|---|
| C1 reward numbers | all numbers from runs | Yes for tables. Prose numbers were hand-typed. | Prose numbers are generated macros |
| C2 bibliography | "every citation checked" | **No.** `law2019ilasp` had a venue that does not exist for that paper (AI Communications 32(2)); it is arXiv:2005.00904. Zhang et al. year wrong (2024). Sen et al. and Garnelo et al. were cited for things those papers do not do. | Fixed |
| C3 statistics | recomputed, consistent | Yes: t = d*sqrt(n), Holm values and medians all re-derive from `summary.json`. Not disclosed: Holm is per environment only; Shapiro-Wilk rejects normality in 5 of 16 t-tests. | Disclosed |
| C4 KeyDoor rule | fixed | Yes. (CHANGES also says "MiniGrid removed entirely", which later rounds reversed.) | - |
| C5 scalability | "only measured runtimes" | **No.** Section 3.6 and the failure map still asserted "200-300 cells with an ILASP backend" and "~10^3 states". Nothing was measured with ILASP. | Removed |
| M1 bias vs rules | "rules ... expressible under the declared bias" | **No.** See Section 1, items 1-2. | Disclosed in 3.2 and Limitations; not fixed by experiment |
| M2 Proposition 1 | restated | Mostly. Proof relied on ILASP optimality although ILASP is not the learner. | Restated for any sound and complete learner |
| M3 DynamicObstacles | removed | Yes | - |
| M4 exclusions | fixed | Yes (matches `ilasp_backend.py`) | - |
| M5 epsilon / ablation env | fixed | Yes | - |
| M6 convergence numbers | fixed, bottleneck explained | Partly. Not disclosed: with width-5 smoothing the convergence episode of any fast agent is 4-5, so ILP(RL) vs TabularMB differences sit at the metric's resolution. | Disclosed |
| M7 noise handling | fixed | Yes | - |
| M8 teleport | "one rule, no per-action case" | Semantics yes; the learner adds one teleport clause per action. | Text says so |
| Round 2 #5 accuracy | "100% at ~10%" | 99.7%. | Macro |
| Round 2 #7 transfer | "A->B 0 learner calls", "A->C exactly 1", KeyDoor "far faster" | **No.** Table: 0.1 +/- 0.3 and 1.1 +/- 0.3; text said "never invoked (zero calls across all seeds)". In KeyDoor transfer is *slower* in steps (298 vs 182), and steps are about equal elsewhere. | Text rewritten: transfer saves learner calls, not interactions |
| Round 3 #1 OpLearn | "isolates the value of negation" | Overstated. OpLearn memorises one effect per exact positive-literal signature; it does not generalise at all. | Described exactly; claim softened |
| Round 3 #2 MiniGrid | medians 162/245, 657/1412; "order of magnitude"; "all p < 0.05" | Medians are from an older run (now 184/245, 768/1412). "Order of magnitude" false for MultiRoom-N2. p < 0.05 holds per environment only; suite-wide Holm gives 0.052 for both DoorKey rows. Plus Section 1 item 3. | Fixed and disclosed |
| Round 4 #1 verbatim MiniGrid rules | test-verified | Yes. `pytest tests`: 8 passed on this Mac (Python 3.12, clingo 5.8.3). | "caught by the learner rather than by us" removed |
| Round 4 #3-4 stochastic | fixed | Yes | - |
| Tier 4 #18 anonymity | toggle present | Yes, but the non-anonymous block carried "Department of Computing, Imperial College London" with nothing in the repo to support it. | Affiliation removed; authors to fill `\authoraffil` |
| Minor: repo URL | "replaced by the released artefact" | No URL was in the paper. | Added (hidden when anonymous) |

Reproduction check done here: Q-learning, Dyna-Q, TabularMB and ILP(RL)
on the four mazes, 30 seeds, rerun on macOS. Steps to convergence and
final return match `summary.json` (largest difference 0.3 steps). DQN,
PPO, StochasticGrid and MiniGrid were **not** rerun (about 1.5 h of CPU
on the original machine according to the logs).

## 4. References

Every new entry was checked against the arXiv API (title, authors) or
Crossref (journal, volume, pages, DOI) on 2026-12-03. Where only the
arXiv record was confirmed, the entry is cited as an arXiv preprint even
if a conference version exists: `delfosse2023nudge`, `hazra2023derrl`,
`xu2021ilp`, `hafner2023dreamerv3`, `wong2024ada`, `tang2024worldcoder`,
`piriyakulkij2025poeworld`. Authors may upgrade these to the published
versions. Not independently confirmed: page range of `law2018noisy`
(removed from the entry), and the Stable-Baselines3 version used.

## 5. Venues (checked on the official pages, 2026-12-03)

| Venue | Deadline | Pages | Review / arXiv policy | Source |
|---|---|---|---|---|
| **TMLR** (primary) | Rolling | Any length | Double-blind. "Authors are also allowed to upload their submissions to arXiv or other preprint servers at any time"; the submission must not link to the named version. | https://jmlr.org/tmlr/author-guide.html , https://jmlr.org/tmlr/acceptance-criteria.html |
| **IJCAI 2027** main track (backup) | Abstract 2027-01-04, paper 2027-01-11, 23:59 AoE | 7 body + 2 references; appendix as supplementary | Double-blind. A non-anonymous arXiv preprint does not cause rejection; the submission itself must be anonymous. | https://2027.ijcai.org/ijcai-2027-call-for-papers-main-track/ |
| ICML 2027 | Abstract 2027-01-14, paper 2027-01-22, AoE | 8 + unlimited refs/appendix | Double-blind. arXiv allowed; must not be advertised as an ICML submission. | https://icml.cc/Conferences/2027/CallForPapers |
| ICAPS 2027 | Abstract 2026-12-07, paper 2026-12-14, UTC-12 | 8 + references | Double-blind. arXiv posting **discouraged** from two weeks before the deadline until notification. | https://icaps27.icaps-conference.org/calls/cfp |
| ECAI 2027 | Paper 2027-04-14 (CFP details not posted) | not posted | not posted | https://ecai2027.org/ |
| KR 2027 | **Not announced.** Estimate Feb-May 2027 (KR 2026: 2026-02-13, 9 pages + refs, double-blind) | estimate | estimate | https://kr.org/KR2027/ , https://kr.org/KR2026/call_main_track.html |
| NeSy 2027, IJCLR/ILP 2027 | **Not announced.** Estimate around June 2027, outside the window | estimate | estimate | https://nesy-ai.org/ |
| RLC 2027 (via RLJ) | Rolling; acceptance by 2027-05-01 for RLC 2027 | not stated | Double-blind, arXiv allowed (subagent read; I did not re-check) | https://rlj.org/submit |

ICML, ECAI, KR, NeSy, IJCLR and RLJ rows come from a research subagent's
reading of the official pages; I re-read TMLR, IJCAI, ICML and ICAPS
myself.

**Recommendation.** Primary: **TMLR**. Its stated criteria are whether
the claims are supported by evidence and whether some of its audience
would be interested; novelty and significance are explicitly not
required. That fits a carefully scoped paper with null results. It has no
page limit and no conflict with an arXiv posting next week. Backup:
**IJCAI 2027** (paper due 2027-01-11), only if the authors want a
conference deadline; it needs a cut to 7 pages and, realistically, the
ILASP experiment (Section 6, item 1) to be competitive. The two cannot be
under review at once (IJCAI forbids dual submission). ICAPS is ruled out
by the arXiv plan and by the date. If the ILASP experiment is done by
spring, KR 2027 and IJCLR 2027 are the natural community venues.

Also note: IJCAI 2027 states that authors "must not use AI to generate
the initial text" and that AI-assisted content must be labelled. This
revision was drafted with AI assistance. The authors must check this
policy (and TMLR's) before choosing, and rewrite or disclose as required.

### Switching template

The body uses only standard packages and `\citep`/`\citet`.
- **TMLR**: get `tmlr.sty` from the official template; replace the VENUE
  PREAMBLE block with `\documentclass[10pt]{article}` +
  `\usepackage{tmlr}` (it loads natbib, author-year); delete the geometry
  and natbib lines and `\bibliographystyle{plainnat}` (use `tmlr.bst`);
  set `\anonymoustrue`. Nothing in the body changes.
- **IJCAI**: `ijcai27.sty` + `named.bst`, two columns. Needs real cuts:
  move Appendix A, Runtime, Stochastic Dynamics and Learned Rules to
  supplementary; listings to `\footnotesize`; tables to `table*`.
- `\anonymoustrue` removes names, affiliation and the repo URL (checked:
  the anonymous PDF contains none of them). The repository itself is
  public and named, so for double-blind review submit code as an
  anonymised zip.

## 6. Remaining gaps the authors must decide

1. **Run ILASP** on the emitted tasks with the full mode bias (and put
   `locked_door`/`link_start` into the bias or drop them). This is the
   single change that would let the paper claim ILP. Without it, consider
   whether "ILP" in the title is defensible.
2. **Equal-information MiniGrid**: give TabularMB the goal, or make
   ILP(RL) discover map and goal.
3. **Transfer**: test steps for significance; find out why KeyDoor
   transfer is slower; add a target where rule learning dominates cost.
4. **Convergence metric**: report unsmoothed steps-to-first-optimal
   episode, and plot curves against steps, not episodes.
5. **Baselines**: a real online operator learner (OLAM or GLIB) or a
   generalising positive-precondition learner; tuned DQN/PPO or drop them.
6. **Save per-seed data** in `results/` so statistics can be recomputed
   without a rerun; record the hardware for the runtime table.
7. **Figures**: PNG only, titles inside the plots, legend says
   "STRIPS-style operators" where the text says OpLearn. Regenerating
   needs the full rerun (1-2 h); I did not do it on this shared Mac.
8. **Out-of-bias failure case**: one experiment with a mechanic outside
   the candidate set.
9. **Affiliations, author order, acknowledgements, AI-use disclosure.**
10. **arXiv now or after item 1?** A preprint is permanent. Posting the
    current, honest version is safe; posting before deciding items 1-2
    fixes the public framing as "rule selection".

## 7. arXiv steps (target: public by about 2026-12-10)

1. **Consent.** All three authors read the PDF and agree in writing to
   post it and to the licence. arXiv treats the submitter as vouching for
   every author.
2. **Account.** One author registers at arxiv.org, ideally with an
   institutional email.
3. **Endorsement.** arXiv "requires that users be endorsed before
   submitting their first paper to arXiv or a new category". If the
   account is not endorsed automatically, start the submission, pick the
   category, and send the six-character endorsement code to an endorser
   (an established cs author; abstract pages have a "Which authors of
   this paper are endorsers?" link). This is the step most likely to take
   days: start it today.
   Source: https://info.arxiv.org/help/endorsement.html
4. **Category.** Primary **cs.AI**; cross-list **cs.LG** and **cs.LO**.
5. **Licence.** Suggested **CC BY 4.0** (compatible with TMLR and IJCAI).
6. **Upload** `paper/ilp-rl-arxiv.tar.gz` (main.tex, main.bbl, refs.bib,
   tables/, figs/; no absolute paths; `\pdfoutput=1` set). It was built
   and checked with tectonic only. arXiv compiles with pdfLaTeX, which was
   not available here: read arXiv's compiled preview before confirming.
7. **Fill in** `\authoraffil` in `main.tex` first, then rerun
   `sh paper/make_arxiv.sh`.
8. **Timing.** Submissions received by 14:00 US Eastern are announced at
   20:00 Eastern the same day, Sunday to Thursday
   (https://info.arxiv.org/help/availability.html). For 12-10, submit by
   Wednesday 12-09 14:00 ET at the latest. New submitters can be held for
   moderation, so aim for Monday 12-07 (my estimate, not an arXiv
   guarantee).
9. **After posting**, the TMLR/IJCAI submission must stay anonymous and
   must not cite or link the arXiv version as the authors' own.

## 8. Submission checklist

1. All three authors approve the final PDF and the framing in Section 1.
2. Affiliations filled; AI-use policy of the chosen venue checked.
3. Decide gaps 1-2 of Section 6: do them, or submit as is.
4. `python gen_tables.py` then `tectonic main.tex`: zero undefined
   references; `git diff paper/tables` empty.
5. `pytest tests` passes (8 tests).
6. Venue template applied; `\anonymoustrue`; page limit met.
7. Anonymous PDF searched for names, repo URL, and "our earlier work".
8. Code zip anonymised (no `.git`, no README author line, no CHANGES.md).
9. Upgrade arXiv-only references to published versions where they exist.
10. arXiv: endorsement obtained, CC BY 4.0, cs.AI + cs.LG + cs.LO,
    preview PDF checked.
