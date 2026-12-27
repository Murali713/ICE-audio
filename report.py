"""Step 3. Tables from dev.csv.gz and test.csv.gz.

    python report.py --work work --out results
    python report.py --work work --out results/grid_US --test grid_US_full.csv.gz
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from compare import RECENT, TOL
from compare import base as compare_base
from implied_clock import ImpliedClock


def base(m):
    return m.map(compare_base)


def load(path):
    D = pd.read_csv(path)
    D["name"] = base(D.method)
    return D


def times(D, tol=TOL):
    d = D[D.period.astype(str).str.lower() == "true"].copy()
    d["ok"] = d.error.abs() <= tol
    return d


def wilson(k, n, z=1.96):
    p, a = k / n, z * z / n
    c, h = (p + a / 2) / (1 + a), z * np.sqrt(p * (1 - p) / n + a / 4 / n) / (1 + a)
    return 100 * (c - h), 100 * (c + h)


def paired(d, a, b, seed=0, reps=4000):
    """Difference in percent correct, interval from resampling whole days, sign test over recordings."""
    k = ["recording", "clip"]
    m = d[d.name == a].set_index(k)[["ok", "day"]].join(d[d.name == b].set_index(k).ok.rename("other"))
    x = m.ok.astype(float) - m.other.astype(float)
    g = pd.DataFrame(dict(x=x, day=m.day)).groupby("day").x.agg(["sum", "size"]).values
    r = np.random.default_rng(seed)
    b_ = [(lambda q: q[:, 0].sum() / q[:, 1].sum())(g[r.integers(0, len(g), len(g))]) for _ in range(reps)]
    rec = x.groupby(level=0).sum()
    w, l = int((rec > 0).sum()), int((rec < 0).sum())
    return 100 * x.mean(), 100 * np.quantile(b_, .025), 100 * np.quantile(b_, .975), w, l, binomtest(w, w + l).pvalue if w + l else 1.0


def decisions(D):
    """Statistics for saying yes or no. Any method may use the first four; `lead` and `ratio` compare the claimed day with
    eight rival days. `clock` is ours: the log-likelihood ratio of the claimed day against another time."""
    k = ["name", "seconds", "recording", "clip"]
    R = D[D.period == "rival"]
    q = D[D.period != "rival"].merge(R.groupby(k).score.max().rename("rival"), on=k, how="inner")
    # every rival day also serves once as a wrong claim, judged against the other rival days: ten wrong claims per clip
    top = R.sort_values("score", ascending=False).groupby(k).score
    e = R.join(top.transform("first").rename("_1")).join(top.transform(lambda x: x.iloc[1]).rename("_2"))
    e["rival"] = np.where(e.score == e["_1"], e["_2"], e["_1"])
    q = pd.concat([q, e.drop(columns=["_1", "_2"]).assign(period="wrong")], ignore_index=True)
    q["raw"] = q.score
    q["margin"] = q.score - q.runner_up
    q["lead"] = q.score - q.rival
    q["ratio"] = np.where(q.rival < 0, 1 - q.score / q.rival, (q.score - q.rival) / q.rival.abs().clip(lower=1e-12))
    if "same" in q:
        ours = q.same.notna()
        days = {key: (g.against.astype(str).values, g.same.values) for key, g in R[R.same.notna()].groupby(k)}
        q["clock"] = np.nan
        for i, key, d in zip(q.index[ours], q.loc[ours, k].itertuples(index=False, name=None), q.against[ours]):
            other = days[key][1][days[key][0] != str(d)]
            q.loc[i, "clock"] = ImpliedClock.log_ratio(q.same[i], q.else_[i], other)[0]
            q.loc[i, "rivals"] = ImpliedClock.log_ratio(q.same[i], -1e30, other)[0]
        q["implied"] = q.same - q.else_
    q["y"] = (q.period == "true").astype(int)
    q["right"] = (q.period == "wrong") | (q.error.abs() <= TOL)
    return q


def rates(g, s, threshold=None, far=.05):
    """Accept rate for right matches at a false-accept rate; a true-day clip placed at a wrong time never counts as right."""
    v = g[s].replace([np.inf, -np.inf], np.nan).fillna(-1e30)
    neg = v[g.y == 0]
    t = np.quantile(neg, 1 - far, method="higher") if threshold is None else threshold
    return dict(auc=roc_auc_score(g.y, v), accept=100 * float(((v > t) & (g.y == 1) & g.right).sum() / (g.y == 1).sum()), false=100 * float((neg > t).mean()), threshold=float(t))


def cllr(l, y):
    """Log-likelihood-ratio cost: 0 for a perfect statement, 1 for one that says nothing. l: natural log of the likelihood ratio."""
    l, y = np.asarray(l, float), np.asarray(y)
    return .5 * (np.logaddexp(0, -l[y == 1]).mean() + np.logaddexp(0, l[y == 0]).mean()) / np.log(2)


def fit_calibration(q):
    """Slope, offset and doubt of our calibration: lowest cost on development claims of all lengths together."""
    f = lambda p: cllr(ImpliedClock.calibrate(q["clock"].values, (np.exp(p[0]), p[1], .5 * expit(p[2]))), q.y)
    p = min((minimize(f, (np.log(a), 0, c), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-10)) for a in (.2, .5, 1) for c in (-6, -4)), key=lambda r: r.fun).x
    return float(np.exp(p[0])), float(p[1]), float(.5 * expit(p[2]))


def logistic(v, y):
    """Calibration of a compared method: logistic regression of its statistic with equal weight of true and wrong claims. Returns a function."""
    v = np.nan_to_num(np.asarray(v, float), nan=-1e30, posinf=1e30, neginf=-1e30)
    lo, hi = np.quantile(v[v > -1e29], [.005, .995])
    m, s = v[v > -1e29].mean(), v[v > -1e29].std() + 1e-12
    x = lambda u: (np.clip(np.nan_to_num(np.asarray(u, float), nan=-1e30, posinf=1e30, neginf=-1e30), lo, hi) - m) / s
    y = np.asarray(y)
    p = minimize(lambda p: cllr(p[0] * x(v) + p[1], y) + 1e-6 * p[0] ** 2, (1., 0.), method="BFGS").x
    return lambda u: p[0] * x(u) + p[1]


STATISTICS = ("raw", "margin", "lead", "ratio")


def best_statistic(g):
    """The statistic of a compared method that separates the claims of the development set best."""
    return max(STATISTICS, key=lambda x: rates(g, x)["auc"])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="results")
    a.add_argument("--test", default="test.csv.gz", help="test file inside the work folder")
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 200)
    dev, test = load(f"{a.work}/dev.csv.gz"), load(f"{a.work}/{a.test}")
    rows, comp = [], []
    for name, D in (("development", dev), ("test", test)):
        for tol in (3, 5, 10, 15):
            d = times(D, tol)
            for (n, s), g in d.groupby(["name", "seconds"]):
                lo, hi = wilson(g.ok.sum(), len(g))
                rows.append(dict(set=name, tolerance_s=tol, method=n, setting=g.method.iloc[0], seconds=s, clips=len(g), correct_pct=100 * g.ok.mean(), low=lo, high=hi))
    A = pd.DataFrame(rows).round(1)
    A.to_csv(f"{a.out}/correct_time.csv", index=False)
    v = A[(A.set == "test") & (A.tolerance_s == TOL)].pivot(index="method", columns="seconds", values="correct_pct")
    print("Correct time within 3 s, test days, %\n", v.sort_values(60, ascending=False).to_string(), "\n")
    d = times(test)
    for s, g in d.groupby("seconds"):
        for n in sorted(set(g.name) - {"Ours", "Ours, unknown recorder"}):
            for o in ("Ours", "Ours, unknown recorder"):
                r = paired(g, o, n)
                comp.append(dict(ours=o, seconds=s, against=n, recent=n in RECENT, gain=r[0], low=r[1], high=r[2], recordings_better=r[3], recordings_worse=r[4], p=r[5]))
    B = pd.DataFrame(comp).round(4)
    B.to_csv(f"{a.out}/paired_gain.csv", index=False)
    print("Gain of our method over the strongest others, test days, points\n", B[B.ours == "Ours"].sort_values(["seconds", "gain"]).groupby("seconds").head(3).round(4).to_string(index=False), "\n")
    q, p, rows = decisions(dev), decisions(test), []
    keep = ~q.name.eq("Ours, unknown recorder"), ~p.name.eq("Ours, unknown recorder")
    q, p = q[keep[0]], p[keep[1]]
    print("Calibration of our ratio, fitted on the development days: slope %.2f, offset %.2f, doubt %.4f\n" % fit_calibration(q[q.name == "Ours"]))
    for (n, s), g in q.groupby(["name", "seconds"]):
        t = p[(p.name == n) & (p.seconds == s)]
        stat = "clock" if n == "Ours" else best_statistic(g)
        cost = cllr(ImpliedClock.calibrate(t["clock"].values) if n == "Ours" else logistic(g[stat], g.y)(t[stat]), t.y)
        for far in (.05, .01):
            tr, own = rates(g, stat, far=far), rates(t, stat, far=far)
            use = rates(t, stat, threshold=tr["threshold"])
            rows.append(dict(method=n, seconds=s, statistic=stat, target_false_pct=100 * far, auc_test=own["auc"], accept_at_exact_rate=own["accept"], accept_dev_threshold=use["accept"], false_dev_threshold=use["false"], cllr=cost))
    R = pd.DataFrame(rows).round(3)
    gains, rng = [], np.random.default_rng(0)
    for (pool, (s, target)), x in ((k, v) for pool in ("published", "control") for k, v in [((pool, g), h) for g, h in R.groupby(["seconds", "target_false_pct"])]):
        o = x[(x.method != "Ours") & (x.method.str.startswith("Strengthened") == (pool == "control"))].sort_values("accept_at_exact_rate").iloc[-1]
        parts = []
        for n, st in (("Ours", "clock"), (o.method, o.statistic)):
            g = p[(p.name == n) & (p.seconds == s)]
            parts.append({d: (np.nan_to_num(h[st].values, nan=-1e30, neginf=-1e30, posinf=1e30), h.y.values, h.right.values) for d, h in g.groupby("day")})
        days = sorted(parts[0])

        def acc(P, pick):
            v, y, ok = (np.concatenate([P[d][i] for d in pick]) for i in range(3))
            return 100 * ((v > np.quantile(v[y == 0], 1 - target / 100, method="higher")) & (y == 1) & ok).sum() / (y == 1).sum()

        draws = [acc(parts[0], c) - acc(parts[1], c) for c in ([days[j] for j in rng.integers(0, len(days), len(days))] for _ in range(2000))]
        a0, a1 = acc(parts[0], days), acc(parts[1], days)
        gains.append(dict(against=pool, seconds=s, target_false_pct=target, ours=a0, best_other=o.method, other=a1, gain=a0 - a1, low=np.quantile(draws, .025), high=np.quantile(draws, .975)))
    G = pd.DataFrame(gains).round(1)
    G.to_csv(f"{a.out}/match_gain.csv", index=False)
    print("Match decision: gain over the strongest published method and the strongest control, test days, points\n", G.to_string(index=False), "\n")
    R.to_csv(f"{a.out}/match_decision.csv", index=False)
    print("Match decision, test days, 5% target\n", R[R.target_false_pct == 5].sort_values(["seconds", "auc_test"], ascending=[True, False]).groupby("seconds").head(6).to_string(index=False))
    print(R[(R.target_false_pct == 1) & (R.seconds > 30)].sort_values(["seconds", "auc_test"], ascending=[True, False]).groupby("seconds").head(4).to_string(index=False))


if __name__ == "__main__":
    main()
