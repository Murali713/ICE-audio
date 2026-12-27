"""Reliability of a single result: probability of the time and likelihood ratio of the decision (real recordings only).

    python figures/confidence.py --work saved_run --homes saved_run/homes --out paper
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from homes_report import read  # noqa: E402
from implied_clock import ImpliedClock  # noqa: E402
from report import cllr, decisions, load, times, wilson  # noqa: E402
from results import BLUE, METHODS, RED, SLATE, plt  # noqa: E402

TEAL, PURPLE = "#0F766E", "#6D28D9"
EDGES = (0, .05, .2, .4, .6, .8, .95, .99, 1.0001)
METHODS = {**METHODS, "Trace tracking 2021": ("Trace tracking", "Trace '21", "zhu2021", "classical")}


def confidence(d, how):
    """How sure a method is of its time, from the score of the best time and of the next one."""
    if how == "probability":
        return d.probability
    gap = d.score - d.runner_up
    return d.score if how == "score" else gap if how == "gap" else gap / d.runner_up.abs().clip(lower=1e-12)


def curve(d, how):
    """Share of the clips kept and share of the kept ones that are timed correctly, from the surest result to the least sure."""
    o = np.argsort(-np.nan_to_num(confidence(d, how).values.astype(float), nan=-1e30), kind="stable")
    ok, n = d.ok.values[o].astype(float), np.arange(1, len(d) + 1)
    return 100 * n / len(d), 100 * np.cumsum(ok) / n


def coverage(x, y, level=95):
    """Largest share of the clips that can be answered so that at least `level` percent of the answers are correct."""
    k = np.flatnonzero((y >= level) & (x * len(x) / 100 >= 10))              # at least ten answers
    return x[k[-1]] if len(k) else 0.


def choose(dev):
    """The best measure of confidence for every compared method: it separates correct from wrong times best on development clips."""
    out = {}
    for m, g in dev.groupby("name"):
        if g.ok.nunique() == 2:
            out[m] = max(("score", "gap", "relative gap"), key=lambda h: roc_auc_score(g.ok, np.nan_to_num(confidence(g, h).values.astype(float), nan=-1e30, posinf=1e30, neginf=-1e30)))
    return out


def reliability(d):
    """Observed share of correct times for groups of stated probability."""
    k, rows = np.digitize(d.probability, EDGES) - 1, []
    for i in range(len(EDGES) - 1):
        g = d[k == i]
        if len(g):
            lo, hi = wilson(g.ok.sum(), len(g))
            rows.append(dict(low_edge=EDGES[i], high_edge=min(EDGES[i + 1], 1), clips=len(g), stated=100 * g.probability.mean(), observed=100 * g.ok.mean(), low=lo, high=hi))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="saved_run")
    p.add_argument("--homes", default="saved_run/homes")
    p.add_argument("--out", default="paper")
    a = p.parse_args()
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    cn, cd = times(load(f"{a.work}/test.csv.gz")), times(load(f"{a.work}/dev.csv.gz"))
    H = pd.concat([read(a.homes, s).assign(set=s) for s in ("test", "test2", "test3")], ignore_index=True)
    H["ok"], hd = H.ok > 0, read(a.homes, "dev", True)
    frozen = {(int(s), m) for s, v in json.load(open(f"{a.homes}/settings.json")).items() for m in v}
    hd = hd[(hd.period == "true") & np.array([(s, m) in frozen for s, m in zip(hd.seconds, hd.method)])].assign(ok=lambda d: d.ok > 0)      # settings for the time
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 6.9), layout="constrained")
    N = {}

    b = ax[0, 0]
    b.plot([0, 100], [0, 100], color="k", lw=1, ls=(0, (5, 2.5)))
    for t, d, c, m in (("China", cn, RED, "o"), ("Homes, A to C", H, BLUE, "s")):
        r = reliability(d[d.name == "Ours"])
        print(t, "\n", r.round(1).to_string(index=False))
        r.round(2).to_csv(f"{a.out}/reliability_{'china' if m == 'o' else 'homes'}.csv", index=False)
        b.errorbar(r.stated, r.observed, yerr=[r.observed - r.low, r.high - r.observed], fmt="none", ecolor=c, lw=1.2, capsize=2.5, zorder=3)
        b.plot(r.stated, r.observed, color=c, lw=1.2, alpha=.7, zorder=3)
        b.scatter(r.stated, r.observed, s=18 + 45 * r.clips / r.clips.max(), marker=m, color=c, ec="k", lw=.7, zorder=4, label=t)
        o = d[d.name == "Ours"]
        for k, lo, hi in (("Sure", .99, 2), ("High", .95, 2), ("Low", -1, .2)):
            g = o[(o.probability >= lo) & (o.probability < hi)]
            N[f"p{'cn' if m == 'o' else 'hm'}{k}"], N[f"p{'cn' if m == 'o' else 'hm'}{k}N"] = f"{100 * g.ok.mean():.1f}", str(len(g))
            N[f"p{'cn' if m == 'o' else 'hm'}{k}Share"] = f"{100 * len(g) / len(o):.0f}"
    b.set(xlim=(-4, 104), ylim=(-4, 104), xlabel="Stated probability $P$ (%)", ylabel="Correct clips (%)", xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100])
    b.legend(loc="upper left", markerscale=.8, borderpad=.4)
    b.set_title("(a) Probability of the time")

    for b, t, d, dev, k in ((ax[0, 1], "(b) China, 60 s", cn, cd, "Cn"), (ax[1, 0], "(c) Homes, test C, 60 s", H[H.set == "test3"], hd, "Hm")):
        how, g = choose(dev[dev.seconds == 60]), d[d.seconds == 60]
        x = np.linspace(1, 100, 397)
        C = {m: curve(g[g.name == m], how.get(m, "gap")) for m in METHODS if m in set(g.name)}
        u = curve(g[g.name == "Ours"], "probability")
        at = lambda q: np.interp(x, *q)
        Q = np.array([at(q) for q in C.values()])
        b.fill_between(x, Q.min(0), Q.max(0), color=BLUE, alpha=.22, lw=0, label="Range of compared")
        b.plot(x, Q.max(0), color=BLUE, lw=1.5, label="Best compared")
        b.plot(x, at(u), color=RED, lw=2.4, label="Proposed", zorder=5)
        b.axhline(95, color="k", lw=.8, ls=":")
        cov = {m: coverage(*q) for m, q in C.items()}
        top, us = max(cov, key=cov.get), coverage(*u)
        print(t, "share answered at 95% correct: proposed", round(us, 1), "best compared", top, round(cov[top], 1), "\n", {m: round(v, 1) for m, v in cov.items()})
        N[f"cov{k}"], N[f"cov{k}Best"], N[f"cov{k}Name"] = f"{us:.0f}", f"{cov[top]:.0f}", METHODS[top][0]
        b.plot(us, 95, "o", ms=7, color=RED, mec="k", mew=.8, zorder=7)
        b.plot(cov[top], 95, "s", ms=6, color=BLUE, mec="k", mew=.8, zorder=7)
        for v, c in ((us, RED), (cov[top], BLUE)):
            left = v > 15
            b.annotate(f"{v:.0f}%", (v, 95), (-3, -6) if left else (7, 0), textcoords="offset points", ha="right" if left else "left", va="top" if left else "center", color=c, zorder=8,
                       bbox=dict(fc="w", ec="none", pad=.6, alpha=.8))
        b.set(xlim=(0, 102), ylim=(0, 104), xlabel="Clips answered (%)", ylabel="Correct among them (%)", xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 95])
        b.set_title(t)

    b = ax[1, 1]
    sets = {"China": decisions(cn_all(a.work)), "homes C": decisions(read(a.homes, "test3", True))}
    for (t, q), ls in zip(sets.items(), ("-", (0, (4, 1.6)))):
        q = q[(q.name == "Ours") & (q.seconds.isin((60, 120)))]
        l = ImpliedClock.calibrate(q["clock"].values) / np.log(10)
        for y, c in ((1, RED), (0, SLATE)):
            v = np.sort(l[q.y == y])
            b.step(np.r_[-3, v, 3], 100 * np.r_[1, 1 - np.arange(len(v)) / len(v), 0], where="pre", color=c, lw=1.8, ls=ls, label=f"{'True' if y else 'Wrong'} day, {t}")
        for s, g in q.groupby("seconds"):
            N[f"cllr{'Cn' if t == 'China' else 'Hm'}{'B' if s == 60 else 'C'}"] = f"{cllr(ImpliedClock.calibrate(g['clock'].values), g.y):.2f}"
        w = l[q.y == 0]
        N[f"mis{'Cn' if t == 'China' else 'Hm'}"] = f"{100 * (w > 1).mean():.1f}"
        print(t, "log10 LR: true", np.quantile(l[q.y == 1], [.05, .5, .95]).round(2), "wrong", np.quantile(w, [.05, .5, .95]).round(2), "wrong above 10:", N[f"mis{'Cn' if t == 'China' else 'Hm'}"], "%")
    b.axvline(0, color="k", lw=.8, ls=":")
    b.set(xlim=(-2.9, 2.9), ylim=(-2, 104), xlabel="Likelihood ratio, at least", ylabel="Claims (%)", yticks=[0, 25, 50, 75, 100])
    b.set_xticks([-2, -1, 0, 1, 2], ["0.01", "0.1", "1", "10", "100"])
    b.set_title("(d) Decision, 60 and 120 s")
    for q in ax.flat:
        q.grid(color="#E5E7EB", lw=.6)
        q.set_axisbelow(True)
    h, l = (u[::-1] + v for u, v in zip(ax[0, 1].get_legend_handles_labels(), b.get_legend_handles_labels()))
    fig.legend(h, l, loc="outside lower center", ncols=4, handlelength=2.2, columnspacing=1.2)
    fig.savefig(f"{a.out}/figures/confidence.png")
    with open(f"{a.out}/numbers_confidence.tex", "w") as f:
        f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in N.items())
    print(N)


def cn_all(work):
    return load(f"{work}/test.csv.gz")


if __name__ == "__main__":
    main()
