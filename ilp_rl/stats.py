"""Statistical analysis (Section 4.4): paired t-tests on per-seed rewards
averaged over the last 20 episodes, Holm-Bonferroni correction, Cohen's d
for paired samples, 95% CIs, Shapiro-Wilk normality check where scipy is
available."""

import math
import numpy as np

try:
    from scipy import stats as _sps
    HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    HAVE_SCIPY = False


def _t_sf(t, df):
    """Two-tailed p-value for the t statistic."""
    if HAVE_SCIPY:
        return 2 * _sps.t.sf(abs(t), df)
    # normal approximation fallback (adequate for df >= 15)
    z = abs(t)
    return 2 * 0.5 * math.erfc(z / math.sqrt(2))


def paired_test(a, b):
    """a, b: per-seed scalars (same seeds). Returns dict with t, p, d, CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / math.sqrt(n)
    t = mean / se if se > 0 else float("inf")
    p = _t_sf(t, n - 1)
    cohens_d = mean / sd if sd > 0 else float("inf")
    tcrit = _sps.t.ppf(0.975, n - 1) if HAVE_SCIPY else 2.045
    ci = (mean - tcrit * se, mean + tcrit * se)
    out = {"n": n, "mean_diff": mean, "t": t, "p": p,
           "cohens_d": cohens_d, "ci95": ci}
    if HAVE_SCIPY and n >= 3:
        out["shapiro_p"] = float(_sps.shapiro(d).pvalue)
    return out


def wilcoxon_test(a, b):
    """Wilcoxon signed-rank test (two-tailed) for paired samples.
    Appropriate for count/time-to-event metrics such as episodes- or
    steps-to-convergence, which are typically non-normal."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if HAVE_SCIPY:
        d = a - b
        if np.all(d == 0):
            return {"stat": 0.0, "p": 1.0}
        res = _sps.wilcoxon(a, b, zero_method="wilcox", method="auto")
        return {"stat": float(res.statistic), "p": float(res.pvalue)}
    # normal approximation fallback
    d = a - b
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return {"stat": 0.0, "p": 1.0}
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    w_plus = ranks[d > 0].sum()
    mu = n * (n + 1) / 4
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (w_plus - mu) / sigma if sigma > 0 else 0.0
    return {"stat": float(w_plus), "p": float(math.erfc(abs(z) / math.sqrt(2)))}


def holm_bonferroni(pvals):
    """Adjusted p-values, Holm step-down."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def compare_all(rewards_by_agent: dict, reference: str = "ILP(RL)",
                last_k: int | None = None):
    """rewards_by_agent: name -> (seeds x episodes) array.
    Compares mean reward over ALL episodes by default (sample-efficiency
    AUC) -- final-window comparisons are non-discriminative once every
    agent reaches the optimum. Returns Holm-adjusted p-values."""
    def metric(arr):
        window = arr if last_k is None else arr[:, -last_k:]
        return window.mean(axis=1)
    ref = metric(rewards_by_agent[reference])
    rows = []
    for name, arr in rewards_by_agent.items():
        if name == reference:
            continue
        other = metric(arr)
        res = paired_test(ref, other)
        res["comparison"] = f"{reference} vs {name}"
        rows.append(res)
    adj = holm_bonferroni([r["p"] for r in rows])
    for r, ap in zip(rows, adj):
        r["p_adjusted"] = ap
    return rows


def compare_convergence(metric_by_agent: dict, reference: str = "ILP(RL)"):
    """Wilcoxon signed-rank tests on a per-seed convergence metric
    (episodes- or steps-to-convergence), Holm-adjusted. This is the primary
    test for the speed claim; reward t-tests are the asymptotic check."""
    ref = np.asarray(metric_by_agent[reference], float)
    rows = []
    for name, vals in metric_by_agent.items():
        if name == reference:
            continue
        res = wilcoxon_test(ref, np.asarray(vals, float))
        res["comparison"] = f"{reference} vs {name}"
        res["median_ref"] = float(np.median(ref))
        res["median_other"] = float(np.median(vals))
        rows.append(res)
    adj = holm_bonferroni([r["p"] for r in rows])
    for r, ap in zip(rows, adj):
        r["p_adjusted"] = ap
    return rows
