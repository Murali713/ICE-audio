"""Result figures and LaTeX tables for the paper, all made from the saved outputs.

    python figures/results.py --work work --out paper
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, gaussian_kde, rankdata, studentized_range, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from report import decisions, load, paired, rates, times, wilson  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 10.2, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": 10.8, "axes.titlelocation": "left",
                     "axes.labelsize": 10.2, "xtick.labelsize": 10.2, "ytick.labelsize": 10.2, "legend.fontsize": 10.2, "savefig.dpi": 400, "axes.linewidth": .8,
                     "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": True, "legend.edgecolor": "k", "legend.fancybox": False})
RED, GREEN = "#C62828", "#15803D"

# name in the files -> (name in the paper, short name, citation key, year group)
METHODS = {
    "Reliable samples 2022": ("Reliable samples", "Reliable '22", "vatansever2022", "recent"),
    "Smooth harmonic 2023": ("Smooth harmonic", "Smooth '23", "xu2023", "recent"),
    "Huber 2023": ("Huber regression", "Huber '23", "korgialas2023huber", "recent"),
    "Extended STFT 2024": ("Extended STFT", "STFT '24", "yalinkilic2024", "recent"),
    "LAD 2024": ("LAD regression", "LAD '24", "korgialas2024lad", "recent"),
    "RELAX 2024": ("RELAX", "RELAX '24", "korgialas2024relax", "recent"),
    "Matrix pencil 2025": ("Matrix pencil", "Pencil '25", "huang2024", "recent"),
    "DeepENF 2025": ("DeepENF", "DeepENF '25", "tsingalis2025", "recent"),
    "AWHR 2025": ("AWHR", "AWHR '25", "zuo2025", "recent"),
    "Trust region 2026": ("Trust region", "TR-ENF '26", "korgialas2026", "recent"),
    "Hilbert 2026": ("Hilbert tracking", "Hilbert '26", "wyton2026", "recent"),
    "MLE 2013": ("MLE", "MLE '13", "bykhovsky2013", "classical"),
    "WMLE 2013": ("Weighted MLE", "WMLE '13", "hajjahmad2013", "classical"),
    "Harmonic selection 2021": ("Harmonic selection", "Select '21", "hua2021clique", "classical"),
}
RECENT = [m for m, v in METHODS.items() if v[3] == "recent"]
CLASSIC = [m for m, v in METHODS.items() if v[3] == "classical"]
COL = dict(zip(METHODS, ["#1D4E9E", "#0F766E", "#6D28D9", "#B45309", "#0E7490", "#4D7C0F", "#9D174D", "#7C2D12", "#4338CA", "#047857", "#A16207", "#BE185D", "#6B7280", "#4B5563", "#374151"]))
SETS = {"China": "test", "US West": "grid_US_full", "France": "grid_FR01_full", "Russia": "grid_RU01_full", "Sweden": "grid_SE01"}


def tick(a, x, y, t="best"):
    a.text(x, y, t, color=GREEN, fontsize=10.2, va="center", ha="center")


def per_recording(d):
    """Percent of a recording's six clips timed correctly (rows: recordings, columns: methods)."""
    return 100 * d.groupby(["recording", "name"]).ok.mean().unstack()


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    r = np.empty(len(p))
    r[o] = np.minimum(q, 1)
    return r


def pv(p):
    return "$<$0.001" if p < .001 else f"{p:.3f}" if p < .1 else f"{p:.2f}"


def comparison(D, out):
    """Box plot over recordings, gain per test day, average ranks."""
    d = times(D["China"])
    M = [m for m in METHODS if m in set(d.name)]
    R = per_recording(d)[["Ours", *M]]
    order = ["Ours", *R[M].mean().sort_values(ascending=False).index]
    R = R[order]
    fig = plt.figure(figsize=(7.16, 6.9), layout="constrained")
    g = fig.add_gridspec(2, 1, height_ratios=[1, 1.35])
    a = fig.add_subplot(g[0])
    r = np.random.default_rng(0)
    for i, m in enumerate(order):
        c = RED if m == "Ours" else COL[m]
        a.boxplot(R[m], positions=[i], widths=.6, showfliers=False, patch_artist=True, boxprops=dict(fc=c, alpha=.25, ec=c), medianprops=dict(color="k", lw=1.2),
                  whiskerprops=dict(color=c), capprops=dict(color=c))
        a.scatter(i + r.uniform(-.2, .2, len(R)), R[m] + r.uniform(-2.5, 2.5, len(R)), s=4, color=c, alpha=.6, lw=0)
        a.scatter([i], [R[m].mean()], marker="D", s=20, fc="w", ec="k", zorder=5, lw=.9)
    a.axvspan(-.45, .45, color="#CFEAD6", zorder=0)
    a.set_xticks(range(len(order)), ["Proposed", *[METHODS[m][1] for m in order[1:]]], rotation=32, ha="right", rotation_mode="anchor")
    a.get_xticklabels()[0].set_color(GREEN)
    a.set(ylim=(-5, 117), yticks=[0, 25, 50, 75, 100], xlim=(-.6, len(order) - .4), ylabel="Correct clips (%)")
    tick(a, 0, 111)
    a.set_title(f"(a) Clips timed within 3 s, {len(R)} test recordings")
    b = fig.add_subplot(g[1])
    day = 100 * d.groupby(["day", "name"]).ok.mean().unstack()[order]
    G = (day["Ours"].values[:, None] - day[order[1:]].values).T
    im = b.imshow(G, cmap="RdBu", vmin=-80, vmax=80, aspect="auto")
    b.set_yticks(range(len(order) - 1), [METHODS[m][1] for m in order[1:]])
    b.set_xticks(range(len(day)), [str(i + 1) for i in range(len(day))])
    b.set_xlabel("Test day")
    b.tick_params(length=0)
    b.set_title("(b) Gain of proposed (points)")
    fig.colorbar(im, ax=b, pad=.01, ticks=[-80, -40, 0, 40, 80], label="Points")
    for (y, x), v in np.ndenumerate(G):
        b.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=10.2, color="w" if abs(v) > 45 else "k")
    K = np.apply_along_axis(rankdata, 1, -R.values)
    n, k = K.shape
    cd = studentized_range.ppf(.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / 6 / n)
    mean = K.mean(0)
    chi = friedmanchisquare(*R.values.T)
    fig.savefig(out)
    plt.close(fig)
    return dict(cd=cd, chi=chi.statistic, p=chi.pvalue, ranks=dict(zip(order, mean)), recordings=n, day_wins=int((G > 0).sum()), day_ties=int((G == 0).sum()), day_cells=G.size)


def cd_diagram(mean, cd, n, out):
    """Critical-difference diagram: average ranks on a line, methods that do not differ joined by a bar."""
    names, r = zip(*sorted(mean.items(), key=lambda q: q[1]))
    k, half = len(r), (len(r) + 1) // 2
    top = int(np.ceil(max(r)))
    fig, a = plt.subplots(figsize=(7.16, 3.3), layout="constrained")
    a.set(xlim=(-3.2, top + 4.2), ylim=(-half - 2.2, 2.2))
    a.axis("off")
    a.plot([1, top], [0, 0], "k", lw=1.2)
    for x in range(1, top + 1):
        a.plot([x, x], [0, .28], "k", lw=1)
        a.text(x, .42, str(x), ha="center", va="bottom", fontsize=10.2)
    a.plot([1, 1 + cd], [1.75, 1.75], "k", lw=1.2)
    for x in (1, 1 + cd):
        a.plot([x, x], [1.55, 1.95], "k", lw=1.2)
    a.text(1 + cd + .2, 1.75, f"CD = {cd:.2f}", va="center", fontsize=10.2)
    a.text(top, 1.75, f"mean rank, {n} recordings", va="center", ha="right", fontsize=10.2)
    groups, last = [], -1
    for i in range(k):
        j = max(q for q in range(k) if r[q] - r[i] <= cd)
        if j > max(i, last):
            groups.append((i, j))
            last = j
    for q, (i, j) in enumerate(groups):
        a.plot([r[i] - .06, r[j] + .06], [-.35 - .32 * q] * 2, color=RED, lw=2.4, solid_capstyle="round")
    y0 = -.35 - .32 * len(groups) - .35
    for i, (m, x) in enumerate(zip(names, r)):
        left = i < half
        y = y0 - (i if left else k - 1 - i) * .92
        end = .4 if left else top + .6
        c = GREEN if m == "Ours" else "k"
        a.plot([x, x, end], [0, y, y], color=c, lw=.9 if m != "Ours" else 1.6)
        t = "Proposed" if m == "Ours" else METHODS[m][1]
        a.text(end + (-.12 if left else .12), y, f"{t}  {x:.1f}" if left else f"{x:.1f}  {t}", ha="right" if left else "left", va="center", color=c, fontsize=10.2)
    a.set_ylim(y0 - half * .92, 2.2)
    fig.savefig(out)
    plt.close(fig)


BLUE, AMBER, SLATE = "#1D4E9E", "#D97706", "#475569"
SINGLE = {"Reliable samples 2022", "Huber 2023", "Extended STFT 2024", "Matrix pencil 2025", "DeepENF 2025", "Trust region 2026", "Hilbert 2026"}   # second harmonic only


def band(a, x, p, n):
    """Wilson interval of a share in percent as a shaded band."""
    lo, hi = np.array([wilson(v / 100 * n, n) for v in p]).T
    a.fill_between(x, lo, hi, color=RED, alpha=.18, lw=0, zorder=4)


def grids(D, out):
    """Radar view: one axis per power grid, one panel per clip length."""
    lab = ["China", "US West", "France", "Russia", "Sweden"]
    th = np.r_[np.arange(5), 0] * 2 * np.pi / 5
    fig = plt.figure(figsize=(7.16, 5.8))
    ax = [fig.add_axes((x, y, .3, .3 * 7.16 / 5.8), projection="polar") for x, y in ((.11, .54), (.595, .54), (.11, .03))]
    for i, (a, s) in enumerate(zip(ax, (30, 60, 120))):
        P = pd.DataFrame({g: 100 * (lambda d: d[d.seconds == s].groupby("name").ok.mean())(times(D[g])) for g in lab})
        O = P.loc[[m for m in METHODS if m in P.index]]
        c = lambda v: np.r_[v, v[0]]
        up, lo, us = c(O.max().values), c(O.min().values), c(P.loc["Ours"].values)
        a.set_theta_offset(np.pi / 2)
        a.set_theta_direction(-1)
        a.fill(th, us, color=RED, alpha=.16, lw=0, zorder=2)
        a.fill(th, up, color="w", lw=0, zorder=2.5)
        a.fill(th, up, color=BLUE, alpha=.30, lw=0, zorder=3)
        a.fill(th, lo, color="w", lw=0, zorder=3.2)
        a.plot(th, up, color=BLUE, lw=1.4, marker="s", ms=3.6, zorder=5, label="Best compared method on each grid")
        a.plot(th, us, color=RED, lw=2.2, marker="o", ms=5, zorder=6, label="Proposed")
        for r in (25, 50, 75, 100):
            a.plot(th, [r] * 6, color="#94A3B8", lw=.5 if r < 100 else .9, zorder=3.5)
        for t in th[:-1]:
            a.plot([t, t], [0, 100], color="#94A3B8", lw=.5, zorder=3.5)
        for j, (t, g) in enumerate(zip(th, lab)):              # name of the grid, then proposed and best compared value
            dx, dy = [(0, 16), (30, 2), (16, -14), (-16, -14), (-28, 2)][j]
            for text, col, ox, oy in ((g, "k", 0, 6), (f"{us[j]:.0f}", RED, -9, -6), (f"{up[j]:.0f}", BLUE, 9, -6)):
                a.annotate(text, (t, 104), (dx + ox, dy + oy), textcoords="offset points", ha="center", va="center", fontsize=10.2, color=col, annotation_clip=False)
        a.set_ylim(0, 108)
        a.set_axis_off()
        a.text(-.35, 1.23, f"({'abc'[i]}) {s} s clips", transform=a.transAxes, fontsize=10.8, va="top")
    h, l = ax[0].get_legend_handles_labels()
    h, l = h[::-1] + [plt.Rectangle((0, 0), 1, 1, fc=BLUE, alpha=.30)], l[::-1] + ["Range of the 14 compared methods"]
    fig.legend(h, [t.replace(" on each grid", "\non each grid").replace("Range of the 14 ", "Range of the 14\n") for t in l], loc="center", bbox_to_anchor=(.745, .24), labelspacing=1, borderpad=1)
    fig.savefig(out)
    plt.close(fig)


def simulation(S, out):
    """Heat ribbons of every method over hum level and clip length, and the advantage in dB."""
    S = S.copy()
    S["ok"] = 100. * (S.error.abs() <= 3)
    P = S.pivot_table(index="method", columns=["seconds", "level_db"], values="ok")
    n = int(S[(S.method == "Ours") & (S.seconds == 60) & (S.level_db == 0)].shape[0])
    L, M = [-20, -16, -12, -8, -4, 0], [m for m in METHODS if m in P.index]
    order = ["Ours", *sorted(M, key=lambda m: -(P.loc[m, [(60, l) for l in L]].mean() + P.loc[m, [(s, 0) for s in (30, 60, 120)]].mean()))]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 4.7), layout="constrained", width_ratios=[1.3, .85, 1.35])
    for a, x, c, t in ((ax[0], np.array(L, float), [(60, l) for l in L], "(a) Hum level, 60 s"), (ax[1], np.arange(3.), [(s, 0) for s in (30, 60, 120)], "(b) Length, 0 dB")):
        fine = np.linspace(x[0], x[-1], 400)
        for i, m in enumerate(order):
            top = m == "Ours"
            im = a.imshow(np.interp(fine, x, P.loc[m, c].values.astype(float))[None], aspect="auto", extent=(x[0], x[-1], i + (.50 if top else .38), i - (.50 if top else .38)), cmap="YlOrRd", vmin=0, vmax=100, interpolation="bilinear")
        a.set(xlim=(x[0], x[-1]), ylim=(len(order) - .5, -.8), xticks=x)
        a.set_yticks(range(len(order)), ["Proposed" if m == "Ours" else METHODS[m][1] for m in order] if a is ax[0] else [])
        a.tick_params(length=0)
        a.spines[:].set_visible(False)
        for i in range(1, len(order)):
            a.add_patch(plt.Rectangle((x[0], i - .38), x[-1] - x[0], .76, fc="none", ec="k", lw=1.3, clip_on=False, zorder=8))
        a.add_patch(plt.Rectangle((x[0], -.5), x[-1] - x[0], 1.0, fc="none", ec=RED, lw=2.6, clip_on=False, zorder=9))
        a.set_title(t)
    ax[0].get_yticklabels()[0].set_color(RED)
    ax[0].set_xlabel("Hum level (dB)")
    ax[1].set_xticklabels([30, 60, 120])
    ax[0].get_xticklabels()[-1].set_ha("right")
    ax[1].get_xticklabels()[0].set_ha("left")
    ax[1].set_xlabel("Clip length (s)")
    cb = fig.colorbar(im, ax=ax[:2], location="bottom", shrink=.6, aspect=32, pad=.02, ticks=[0, 25, 50, 75, 100])
    cb.set_label("Correct clips (%)")
    cb.outline.set_linewidth(1.2)
    a = ax[2]
    Q = P.loc[M, [(60, l) for l in L]].values.astype(float)
    us = P.loc["Ours", [(60, l) for l in L]].values.astype(float)
    a.fill_between(L, Q.min(0), Q.max(0), color=BLUE, alpha=.22, lw=0, label="Range of the 14 compared methods")
    a.plot(L, Q.max(0), color=BLUE, lw=1.6, marker="s", ms=4, label="Best compared method")
    band(a, L, us, n)
    a.plot(L, us, color=RED, lw=2.6, marker="o", ms=6, label="Proposed", zorder=8)
    y = Q.max(0)[-1]
    x0 = L[2]                                             # proposed already exceeds that value at this level
    assert us[2] > y > us[1]
    a.annotate("", (x0, y), (0, y), arrowprops=dict(arrowstyle="<->", color="k", lw=1.2, shrinkA=3, shrinkB=0), zorder=9)
    a.text(-6, y + 2.5, "12 dB", ha="center", va="bottom", fontsize=10.2, bbox=dict(fc="w", ec="none", pad=1, alpha=.85), zorder=9)
    a.set(xlabel="Hum level (dB)", ylabel="Correct clips (%)", xticks=L, xlim=(-20.6, .8), ylim=(-2, 100))
    a.grid(color="#E5E7EB", lw=.6)
    a.set_axisbelow(True)
    a.set_title("(c) Advantage, 60 s")
    h, l = a.get_legend_handles_labels()
    a.legend([h[2], h[1], h[0]], [l[2], l[1], l[0].replace(" the 14", "")], loc="upper center", bbox_to_anchor=(.42, -.2), handlelength=1.6, borderpad=.5)
    fig.savefig(out)
    plt.close(fig)
    return P


def match_plane(D, out):
    """Top: the decision plane of the proposed score. Bottom: accepted true against accepted false matches."""
    q = decisions(D["China"])
    lens = (30, 60, 120)
    dev = decisions(D["dev"])
    theta = {s: rates(dev[(dev.name == "Ours") & (dev.seconds == s)], "clock", far=.01)["threshold"] for s in lens}
    fig, ax = plt.subplots(2, 3, figsize=(7.16, 6.4), layout="constrained")
    for i, s in enumerate(lens):
        a, z = ax[0, i], q[(q.seconds == s) & (q.name == "Ours")]
        x, y = np.clip((z.free - z.steady).fillna(0), 0, None) + 20, np.maximum(z.lead + 10, 1.0)
        X, Y = (18, 2e4), (.8, 1.5e4)
        g = np.array(X)
        a.fill_between(g, theta[s] * g, Y[1], color="#DCFCE7", lw=0, zorder=0)
        a.plot(g, theta[s] * g, color=GREEN, lw=1.6, zorder=6)
        w, r = z.y.values == 0, z.right.values.astype(bool)
        a.plot(x[w], y[w], "o", ms=2.6, color=SLATE, alpha=.35, mew=0, zorder=2, label="Wrong day")
        a.plot(x[~w & ~r], y[~w & ~r], "D", ms=3.4, mfc="w", mec=AMBER, mew=1, zorder=5, label="True day, wrong time")
        a.plot(x[~w & r], y[~w & r], "o", ms=4, color=RED, mec="w", mew=.4, zorder=4, label="True day, correct time")
        a.set(xscale="log", yscale="log", xlim=X, ylim=Y)
        a.set_xticks([20, 100, 1000, 1e4], ["20", "100", "1k", "10k"])
        a.set_yticks([1, 10, 100, 1000, 1e4], ["≤1", "10", "100", "1k", "10k"])
        a.minorticks_off()
        a.set_title(f"({'abc'[i]}) Decision, {s} s")
        a.text(.53, .98, "accept", transform=a.transAxes, color=GREEN, fontsize=10.2, va="top")
        a.text(.96, .13, "reject", transform=a.transAxes, color=SLATE, fontsize=10.2, ha="right", bbox=dict(fc="w", ec="none", pad=.6, alpha=.8), zorder=7)
        b, z = ax[1, i], q[q.seconds == s]
        f, C = np.geomspace(.1, 100, 121), {}
        for m in ["Ours", *[m for m in METHODS if m in set(z.name)]]:
            h = z[z.name == m]
            st = "clock" if m == "Ours" else max(("raw", "margin", "lead", "ratio"), key=lambda x: rates(h, x)["auc"])
            v = h[st].replace([np.inf, -np.inf], np.nan).fillna(-1e30).values
            yy, ok = h.y.values == 1, h.right.values.astype(bool)
            t = np.sort(v[~yy])[::-1]
            C[m] = np.array([100 * ((v > t[min(int(p / 100 * len(t)), len(t) - 1)]) & yy & ok).sum() / yy.sum() for p in f])
        n, Q = int((z[z.name == "Ours"].y == 1).sum()), np.array([C[m] for m in C if m != "Ours"])
        b.fill_between(f, Q.min(0), Q.max(0), color=BLUE, alpha=.22, lw=0, label="Range of the 14 compared methods")
        b.plot(f, Q.max(0), color=BLUE, lw=1.5, label="Best compared")
        band(b, f, C["Ours"], n)
        b.plot(f, C["Ours"], color=RED, lw=2.4, label="Proposed", zorder=8)
        k = int(np.argmin(np.abs(f - 1)))
        u, o = C["Ours"][k], Q.max(0)[k]
        b.plot([1, 1], [o, u], color="k", lw=1.1, zorder=8.5)
        b.plot(1, u, "o", ms=6, color=RED, mec="k", mew=.7, zorder=9)
        b.plot(1, o, "s", ms=5, color=BLUE, mec="k", mew=.7, zorder=9)
        b.annotate(f"{u:.0f}%", (1, u), (-5, 4), textcoords="offset points", ha="right", va="bottom", color=RED, fontsize=10.2, zorder=9)
        b.annotate(f"{o:.0f}%", (1, o), (5, -4), textcoords="offset points", ha="left", va="top", color=BLUE, fontsize=10.2, zorder=9, bbox=dict(fc="w", ec="none", pad=.5, alpha=.7))
        b.set(xscale="log", xlim=(.1, 100), ylim=(-6, 103))
        b.set_xticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        b.minorticks_off()
        b.grid(color="#E5E7EB", lw=.6)
        b.set_axisbelow(True)
        b.set_title(f"({'def'[i]}) Accepted, {s} s")
        print(f"threshold {theta[s]:.2f}, accepted at 1% false, {s} s: proposed {u:.1f}, best compared {o:.1f}")
        if i:
            a.set_yticklabels([])
            b.set_yticklabels([])
    ax[0, 0].set_ylabel(r"Lead $\Lambda$ + 10 (nats)")
    ax[1, 0].set_ylabel("True matches accepted (%)")
    ax[0, 1].set_xlabel(r"Free-clock gain $\Gamma$ + 20 (nats)")
    ax[1, 1].set_xlabel("False matches accepted (%)")
    h, l = ax[0, 0].get_legend_handles_labels()
    k, j = ax[1, 0].get_legend_handles_labels()
    ax[0, 0].figure.legend(h[::-1] + [plt.Line2D([], [], color=GREEN, lw=1.6)], l[::-1] + ["Threshold"], loc="outside upper center", ncols=4, markerscale=1.4)
    fig.legend(k[::-1], j[::-1], loc="outside lower center", ncols=3)
    fig.savefig(out)
    plt.close(fig)


def compressed(D, work, out):
    """Robustness plane: correct clips after the channel against correct clips of the original recording."""
    A = {"none": times(D["China"])}
    A.update({c: times(load(f"{work}/audio_{c}.csv.gz")) for c in list(CODECS)[1:] if os.path.exists(f"{work}/audio_{c}.csv.gz")})
    P = pd.concat({c: 100 * d.groupby(["name", "seconds"]).ok.mean().unstack() for c, d in A.items()}, axis=1)
    M = [m for m in METHODS if m in P.index]
    fig, ax = plt.subplots(2, 3, figsize=(7.16, 5.6), layout="constrained")
    mk, size = {30: "^", 60: "s", 120: "o"}, {30: 6.6, 60: 5.6, 120: 6.2}
    fill = {BLUE: "#A9C5F0", AMBER: "#FBCB85"}
    for i, (a, c) in enumerate(zip(ax.flat, [c for c in A if c != "none"])):
        a.plot([0, 110], [0, 110], color="k", lw=1.2, ls=(0, (5, 2.5)), zorder=1)
        for col, single in ((BLUE, False), (AMBER, True)):
            for s in mk:
                g = [m for m in M if (m in SINGLE) == single]
                a.plot(P.loc[g, ("none", s)], P.loc[g, (c, s)], mk[s], ms=size[s], mfc=fill[col], mec=col, mew=1, zorder=3)
        for s in mk:
            u, v = P.loc["Ours", ("none", s)], P.loc["Ours", (c, s)]
            a.plot(u, v, mk[s], ms=size[s] + 5, color=RED, mec="k", mew=1.3, zorder=6)
            dx, dy, ha = {30: (9, -1, "left") if c == "gsm" else (-5, 13, "right"), 60: (-10, 1, "right"), 120: (-8, 8, "right")}[s]
            a.annotate(f"{v:.0f}", (u, v), (dx, dy), textcoords="offset points", ha=ha, va="center", color=RED, fontsize=10.2, zorder=7)
        a.set(xlim=(-5, 113), ylim=(-6, 114), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100], aspect="equal")
        a.grid(color="#E5E7EB", lw=.7)
        a.set_axisbelow(True)
        for z in a.spines.values():
            z.set_linewidth(1.2)
        a.set_title(f"({'abcde'[i]}) {CODECS[c]}")
        a.set_ylabel("After channel (%)" if i % 3 == 0 else "")
        a.set_xlabel("Original (%)")
    a = ax[1, 2]
    a.set_axis_off()
    e = lambda **k: plt.Line2D([], [], ls="none", **k)
    a.legend([e(marker="o", ms=10, color=RED, mec="k", mew=1.3), e(marker="o", ms=7, mfc=fill[BLUE], mec=BLUE), e(marker="o", ms=7, mfc=fill[AMBER], mec=AMBER),
              *[e(marker=mk[s], ms=7, mfc="w", mec="k", mew=1.1) for s in mk], plt.Line2D([], [], color="k", lw=1.2, ls=(0, (5, 2.5)))],
             ["Proposed", "Harmonics 2–7", "Second harmonic only", "30 s clips", "60 s clips", "120 s clips", "No loss"], loc="center", fontsize=10.2, labelspacing=.75, borderpad=1)
    fig.savefig(out)
    plt.close(fig)
    return P, A


def ablation(T, out):
    T = T[(T.set == "test") & (T.variant != "Full method")]
    P = T.pivot(index="variant", columns="seconds", values="loss")
    P = P.loc[P.mean(axis=1).sort_values(ascending=False).index]
    lo, hi = (T.pivot(index="variant", columns="seconds", values=c).loc[P.index] for c in ("low", "high"))
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 3.3), sharey=True, layout="constrained")
    for a, s in zip(ax, (30, 60, 120)):
        v = P[s].values
        sure = lo[s].values > 0
        a.barh(range(len(P)), v, color=[RED if k else "#E9A8A3" for k in sure], ec="k", lw=.5, height=.68)
        a.errorbar(v, range(len(P)), xerr=[v - lo[s], hi[s] - v], fmt="none", ecolor="k", lw=.7, capsize=1.5)
        a.axvline(0, color="k", lw=.7)
        a.set_yticks(range(len(P)), P.index)
        a.set_ylim(len(P) - .5, -.5)
        a.set_xticks([0, 25, 50, 75])
        a.set_title(f"({'abc'[(30, 60, 120).index(s)]}) {s} s clips")
    ax[1].set_xlabel("Loss of correct clips after the change (points)")
    fig.savefig(out)
    plt.close(fig)


def ridge(a, v, y, c, height=.82):
    """Density of log10(v) on a baseline at y, with the median as a tick and its value kept for the label."""
    v = np.log10(v[v > 0])
    x = np.linspace(v.min() - .25, v.max() + .25, 300)
    d = gaussian_kde(v, .35)(x)
    d = d / d.max() * height
    a.fill_between(10 ** x, y, y + d, color=c, alpha=.35, lw=0, zorder=3)
    a.plot(10 ** x, y + d, color=c, lw=1.3, zorder=4)
    m = np.median(v)
    a.plot([10 ** m] * 2, [y, y + np.interp(m, x, d)], color=c, lw=2, zorder=5, solid_capstyle="butt")
    return 10 ** m


def wrong_clock(csv, D, out):
    """Ridges: the clock that a wrong time needs, from the grid references alone, against what recorders do at the true time."""
    R = pd.read_csv(csv)
    names = {"Sweden": "Sweden", "China": "China", "US West": "US West", "France/Germany": "France", "Russia": "Russia"}
    ok = times(pd.concat([D["dev"], D["China"]]))
    ok = ok[(ok.name == "Ours") & ok.ok]
    fig, ax = plt.subplots(2, 3, figsize=(7.16, 6.2), layout="constrained", height_ratios=[6.2, 5])
    for i, s in enumerate((30, 60, 120)):
        a, b = ax[0, i], ax[1, i]
        q = R[R.seconds == s]
        med = [ridge(a, q[q.grid == g].poly_ppm.values, 5 - k, BLUE) for k, g in enumerate(names)]
        rec = ridge(a, ok[ok.seconds == s].wander.values, 0, RED)
        low = min(med)
        a.annotate("", (low, .5), (rec, .5), arrowprops=dict(arrowstyle="<->", color="k", lw=1.1, shrinkA=0, shrinkB=0), zorder=7)
        a.text(np.sqrt(low * rec) * 1.25, .56, rf"$\times${low / rec:.0f}", ha="center", va="bottom", fontsize=10.2, zorder=8, bbox=dict(fc="w", ec="none", pad=.6, alpha=.85))
        a.plot([low] * 2, [.35, 5 - med.index(low)], color="k", lw=.8, ls=":", zorder=2)
        a.set(xscale="log", xlim=(.25, 3000), ylim=(-.12, 6))
        a.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        a.set_title(f"({'abc'[i]}) Clock variation, {s} s")
        for k, g in enumerate(names):
            m = ridge(b, q[q.grid == g].best_ms.values * 1e3, 4 - k, "#0F766E")
            b.text(2.9, 4 - k + .3, f"{m:.0f}", fontsize=10.2, color="#0F766E", ha="left", va="center")
        b.set(xscale="log", xlim=(2.5, 6000), ylim=(-.12, 5))
        b.set_xticks([10, 100, 1000], ["10", "100", "1000"])
        b.set_title(f"({'def'[i]}) Clock error, {s} s")
        for z, l in ((a, [*names.values(), "Recorders"]), (b, list(names.values()))):
            z.minorticks_off()
            z.grid(axis="x", color="#E5E7EB", lw=.7)
            z.set_axisbelow(True)
            z.set_yticks(np.arange(len(l))[::-1] + .3, l if i == 0 else [""] * len(l))
            z.tick_params(axis="y", length=0)
            for y in range(len(l)):
                z.axhline(y, color="#94A3B8", lw=.6, zorder=1)
    ax[0, 0].get_yticklabels()[-1].set_color(RED)
    ax[0, 1].set_xlabel("Variation of the clock rate (ppm)")
    ax[1, 1].set_xlabel("Clock error at the best wrong time (µs)")
    fig.savefig(out)
    plt.close(fig)


def analysis(out):
    """Two plots of the analysis: energy loss against the harmonic number, and clock variation against the frequency difference."""
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.35), layout="constrained")
    h = np.arange(1, 31)
    x = np.linspace(-1, 1, 4001)
    r = x ** 2 - (x ** 2).mean()
    r /= r.std()
    for us, c in ((30, "#1D4E9E"), (130, "#6D28D9"), (440, RED)):
        k = 2 * np.pi * 50 * us * 1e-6 * h
        ax[0].plot(h, 100 * (1 - np.abs(np.exp(1j * np.outer(k, r)).mean(1)) ** 2), color=c, lw=1.6, label=f"{us} µs")
        ax[0].plot(h, np.minimum(100 * k ** 2, 200), color=c, lw=.9, ls=(0, (3, 2)))
    ax[0].set(xlim=(1, 30), ylim=(0, 100), xlabel="Harmonic $h$", ylabel="Energy loss (%)", xticks=[2, 10, 20, 30])
    for t, x, y, c in (("440 µs", 15.3, 72, RED), ("130 µs", 24.4, 42, "#6D28D9"), ("30 µs", 24, 13, "#1D4E9E")):
        ax[0].text(x, y, t, color=c, ha="center")
    ax[0].set_title("(a) Loss")
    f = np.linspace(0, 20, 50)
    ax[1].plot(f, 20 * f, color="#111827", lw=1.6)
    ax[1].axhspan(0, 14, color=GREEN, alpha=.3, lw=0)
    ax[1].text(19.5, 25, "quartz", color=GREEN, ha="right")
    ax[1].text(6, 255, "20 ppm\nper mHz", ha="center")
    ax[1].set(xlim=(0, 20), ylim=(0, 400), xlabel="Frequency gap (mHz)", ylabel="Clock change (ppm)", xticks=[0, 10, 20])
    ax[1].set_title("(b) Implied clock")
    fig.savefig(out)
    plt.close(fig)


def validation(L, out):
    """Energy lost at the best wrong time: measured on recordings against the loss predicted from the grid log."""
    d = L[(L.energy_true > 30)].copy()
    d["measured"] = 100 * (1 - (d.energy_wrong - 1) / (d.energy_true - 1))
    d["predicted"] *= 100
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.95), layout="constrained")
    a = ax[0]
    pal = {30: "#1D4E9E", 60: "#6D28D9", 120: RED}
    for s in (120, 60, 30):
        g = d[d.seconds == s]
        a.scatter(g.predicted, g.measured, s=3, color=pal[s], alpha=.35, lw=0, label=f"{s} s")
    a.plot([0, 100], [0, 100], color="k", lw=.9, ls="--")
    a.set(xlim=(0, 100), ylim=(-25, 103), xlabel="Predicted loss (%)", ylabel="Measured loss (%)")
    a.legend(loc="lower right", markerscale=3, handletextpad=.1, borderpad=.3)
    a.set_title("(a) Prediction")
    b = ax[1]
    q = L[L.seconds == 60]
    b.scatter(100 * q.bound, 100 * q.exact, s=3, color="#6D28D9", alpha=.35, lw=0)
    b.plot([1e-2, 1e2], [1e-2, 1e2], color="k", lw=.9, ls="--")
    b.set(xscale="log", yscale="log", xlim=(1e-2, 1e4), ylim=(1e-2, 150), xlabel="Bound of Eq. (3) (%)", ylabel="Loss after best line (%)")
    b.set_title("(b) Bound, 60 s")
    c = ax[2]
    for s in (30, 60, 120):
        g = L[L.seconds == s].groupby("h").predicted.median() * 100
        c.plot(g.index, g.values, color=pal[s], lw=1.5, marker=".", ms=5, label=f"{s} s")
    c.set(xlabel="Harmonic $h$", ylabel="Median loss (%)", ylim=(0, 100), xticks=[2, 10, 20, 30])
    c.set_title("(c) Median loss")
    fig.savefig(out)
    plt.close(fig)
    x = d[["predicted", "measured"]]
    return dict(corr=x.corr().iloc[0, 1], n=len(x), mean_gap=(x.measured - x.predicted).median(), above=int((L.exact > L.bound + 1e-9).sum()), total=len(L))


CODECS = {"none": "Original", "mp3": "MP3 32", "aac": "AAC 32", "opus16": "Opus 16 voice", "phone": "Phone line", "gsm": "GSM phone"}


def sensitivity(csv, out):
    """Settings of our method changed one at a time, development days."""
    T = pd.read_csv(csv)
    base = T[T.setting == "base"].iloc[0]
    lab = {"block": ("(a) Block (s)", 3.0), "top": ("(b) Highest harmonic", 30), "pool": ("(c) Noise pooling", .5), "clock_sd": ("(d) Clock prior (ppm)", 4.0)}
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 4.3), sharey=True, layout="constrained")
    for a, (k, (t, v0)) in zip(ax.flat, lab.items()):
        g = pd.concat([T[T.setting == k], pd.DataFrame([{**base, "setting": k, "value": v0}])]).sort_values("value")
        for s, c in (("30", "#1D4E9E"), ("60", RED)):
            a.plot(range(len(g)), g[s], color=c, lw=1.5, marker="o", ms=3.5, label=f"{s} s")
            a.plot(list(g.value).index(v0), g[g.value == v0][s], "o", mfc="none", mec="k", ms=8, mew=1.1)
        a.set_xticks(range(len(g)), [f"{v:g}" for v in g.value])
        a.set(ylim=(0, 100))
        a.set_title(t)
    for a in ax[:, 0]:
        a.set_ylabel("Correct (%)")
    ax[0, 0].legend(loc="lower right", borderpad=.3)
    fig.savefig(out)
    plt.close(fig)


# ---- tables ----------------------------------------------------------------------------------------------------------
def cell(v, best, second):
    return rf"\textbf{{{v:.1f}}}" if v >= best - 1e-9 else rf"\underline{{{v:.1f}}}" if v >= second - 1e-9 and second > 0 else f"{v:.1f}"


def table(rows, path):
    with open(path, "w") as f:
        f.write("\n".join(rows) + "\n")


def cite(m):
    return f"{METHODS[m][0]}~\\cite{{{METHODS[m][2]}}} & {m.split()[-1]}"


def body(P, methods, cols):
    """Rows for a table of percentages; best bold, second underlined, over all shown rows."""
    S = P.loc[["Ours", *methods], cols]
    top = {c: np.sort(S[c].unique())[::-1][:2] for c in cols}
    line = lambda m: " & ".join(cell(S.loc[m, c], *top[c]) for c in cols)
    return S, line


def tables(D, S, out):
    d = times(D["China"])
    M = [m for m in METHODS if m in set(d.name)]
    P = 100 * d.groupby(["name", "seconds"]).ok.mean().unstack()
    Sm = S.copy()
    Sm["ok"] = 100. * (Sm.error.abs() <= 3)
    R = per_recording(d)[["Ours", *M]]
    K = pd.Series(np.apply_along_axis(rankdata, 1, -R.values).mean(0), index=R.columns)
    raw, info = [], {}
    for m in M:
        x = R["Ours"] - R[m]
        p = wilcoxon(x[x != 0]).pvalue if (x != 0).any() else 1
        g = paired(d, "Ours", m)
        raw.append((m, p, (x > 0).sum(), (x < 0).sum(), g))
    h = holm([q[1] for q in raw])
    info = {q[0]: (*q[2:], hh) for q, hh in zip(raw, h)}
    _, line = body(P, M, [30, 60, 120])
    rows = [rf"\textbf{{ICE (proposed)}} & -- & {line('Ours')} & {R['Ours'].mean():.1f} & {K['Ours']:.1f} & -- & -- & -- \\", r"\midrule"]
    for title, L in (("Methods of 2022--2026", RECENT), ("Classical reference", CLASSIC)):
        rows.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for m in [m for m in L if m in M]:
            w, l, g, hh = info[m]
            rows.append(rf"{cite(m)} & {line(m)} & {R[m].mean():.1f} & {K[m]:.1f} & {g[0]:.1f} [{g[1]:.0f}, {g[2]:.0f}] & {w}/{l} & {pv(hh)} \\")
    table(rows, f"{out}/tab_main.tex")
    cols, big = [], {}
    for g in SETS:
        q = times(D[g])
        big[g] = 100 * q.groupby(["name", "seconds"]).ok.mean().unstack()
    B = pd.concat(big, axis=1)
    cols = [c for c in B.columns if c[0] != "China"]
    _, line = body(B, M, cols)
    rows = [rf"\textbf{{ICE (proposed)}} & -- & {line('Ours')} \\", r"\midrule"]
    for title, L in (("Methods of 2022--2026", RECENT), ("Classical reference", CLASSIC)):
        rows.append(rf"\multicolumn{{14}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        rows += [rf"{cite(m)} & {line(m)} \\" for m in L if m in M]
    table(rows, f"{out}/tab_grids.tex")
    P = Sm.pivot_table(index="method", columns=["seconds", "level_db"], values="ok")
    cols = [(60, l) for l in (-20, -16, -12, -8, -4, 0)] + [(30, -8), (30, 0), (120, -8), (120, 0)]
    MS = [m for m in M if m in P.index]
    _, line = body(P, MS, cols)
    rows = [rf"\textbf{{ICE (proposed)}} & {line('Ours')} \\", r"\midrule"] + [rf"{METHODS[m][0]}~\cite{{{METHODS[m][2]}}} & {line(m)} \\" for m in MS]
    table(rows, f"{out}/tab_simulation.tex")
    acc = {}
    for g in ("China", "US West", "France", "Russia"):
        dv, q = decisions(D["dev"]), decisions(D[g])
        for m in ["Ours", *M]:
            for s in (60, 120):
                st = "clock" if m == "Ours" else max(("raw", "margin", "lead", "ratio"), key=lambda x: rates(dv[(dv.name == m) & (dv.seconds == s)], x)["auc"])
                t = q[(q.name == m) & (q.seconds == s)]
                for far in (.05, .01):
                    acc.setdefault((g, s, far), {})[m] = rates(t, st, far=far)["accept"]
    A = pd.DataFrame(acc)
    A.to_csv(f"{out}/match_all.csv")
    cols = [(g, s, .01) for g in ("China", "US West", "France", "Russia") for s in (60, 120)]
    _, line = body(A, M, cols)
    rows = [rf"\textbf{{ICE (proposed)}} & -- & {line('Ours')} \\", r"\midrule"]
    for title, L in (("Methods of 2022--2026", RECENT), ("Classical reference", CLASSIC)):
        rows.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        rows += [rf"{cite(m)} & {line(m)} \\" for m in L if m in M]
    table(rows, f"{out}/tab_match.tex")
    return info, B, A


def settings_table(path_in, out, seconds=("30", "60", "120"), methods=None):
    """The form, window and matching rule that the development days chose for every compared method."""
    S = json.load(open(path_in))
    rule = {"MSE": "E", "offset-free MSE": "E0", "CC": "C", "masked 2025": "M", "dynamic 2014": "D"}
    form = {"filter 1600": "2 s filter", "filter 4000": "5 s filter", "their band": "narrow", "wide band": "wide", "narrow band": "narrow", "their box": r"$\pm0.25$ Hz", "0.1 Hz box": r"$\pm0.1$ Hz",
            "their order": "auto order", "order 4": "order 4", "their order, no wavelet": "auto order, no wavelet", "order 4, no wavelet": "order 4, no wavelet",
            "no filter": "no filter", "second harmonic": "2nd harm."}
    rows = []
    methods = methods or METHODS
    for m in methods:
        q = []
        for s in seconds:
            x = next((x for x in S[s] if x.split(" | ")[0].split(" (")[0] == m), None)
            if x is None:
                q.append("--")
                continue
            n, r, w = x.split(" | ")
            f = n[n.index("(") + 1: -1] if "(" in n else ""
            f = form.get(f, f).replace("clip only", "clip").replace(" s", "~s")
            q.append(", ".join(v for v in (f, rule[r], w) if v))
        rows.append(f"{methods[m][0]} & " + " & ".join(q) + r" \\")
    table(rows, out)


def compressed_table(P, path):
    M = [m for m in METHODS if m in P.index]
    C = [c for c in CODECS if c in P.columns.get_level_values(0) and c != "none"]
    cols = [(c, s) for c in C for s in (60, 120)]
    _, line = body(P, M, cols)
    rows = [rf"\textbf{{ICE (proposed)}} & {line('Ours')} \\", r"\midrule"] + [rf"{METHODS[m][0]}~\cite{{{METHODS[m][2]}}} & {line(m)} \\" for m in M]
    table(rows, path)


def ablation_table(T, M, path):
    T = T[T.set == "test"]
    P = T.pivot(index="variant", columns="seconds", values="correct_pct")
    lo = T.pivot(index="variant", columns="seconds", values="low")
    order = [v for v in dict.fromkeys(T.variant)]
    f = lambda v, s: rf"\textbf{{{P.loc[v, s]:.1f}}}" if lo.loc[v, s] > 0 else f"{P.loc[v, s]:.1f}"
    rows = [v + " & " + " & ".join(f(v, s) for s in (30, 60, 120)) + r" \\" for v in order]
    rows.insert(1, r"\midrule")
    rows += [r"\midrule", r"\multicolumn{4}{@{}l}{\textit{Decision, 1\% false matches}} \\"]
    for g, n in (("Wuhan, test", "China"), ("US West", "US West"), ("France, German reference", "France / Germany"), ("Russia", "Russia")):
        for s, l in (("Full score", "full score"), ("Lead only", "lead alone")):
            q = M[(M.grid == g) & (M.score == s)].set_index("seconds").accepted_at_1pct
            rows.append(f"{n}, {l} & " + " & ".join(f"{q[x]:.1f}" for x in (30, 60, 120)) + r" \\")
    table(rows, path)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="paper")
    a.add_argument("--ablation", default="results/ablation_time.csv")
    a.add_argument("--wrong", default="saved_run/implied_wrong_times.csv")
    a.add_argument("--sensitivity", default="results/sensitivity.csv")
    a = a.parse_args()
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    D = {g: load(f"{a.work}/{f}.csv.gz") for g, f in {**SETS, "dev": "dev"}.items()}
    S = pd.read_csv(f"{a.work}/simulation.csv.gz")
    f = f"{a.out}/figures/"
    q = comparison(D, f + "comparison.png")
    print("comparison:", q)
    cd_diagram(q["ranks"], q["cd"], q["recordings"], f + "ranks.png")
    grids(D, f + "grids.png")
    print(simulation(S, f + "simulation.png").round(0).to_string())
    match_plane(D, f + "match.png")
    if os.path.exists(a.wrong):
        wrong_clock(a.wrong, D, f + "wrong_clock.png")
    if os.path.exists(a.ablation):
        T = pd.read_csv(a.ablation)
        ablation(T, f + "ablation.png")
        ablation_table(T, pd.read_csv(a.ablation.replace("_time", "_match")), f"{a.out}/tab_ablation.tex")
    analysis(f + "analysis.png")
    if os.path.exists(f"{a.work}/loss_check.csv.gz"):
        print("loss check:", validation(pd.read_csv(f"{a.work}/loss_check.csv.gz"), f + "validation.png"))
    P, _ = compressed(D, a.work, f + "compressed.png")
    compressed_table(P, f"{a.out}/tab_compressed.tex")
    print(P.round(1).to_string())
    if os.path.exists(a.sensitivity):
        sensitivity(a.sensitivity, f + "sensitivity.png")
    settings_table(f"{a.work}/settings.json", f"{a.out}/tab_settings.tex")
    info, B, A = tables(D, S, a.out)
    for m, (w, l, g, h) in info.items():
        print(f"{m:26s} better on {w}, worse on {l} recordings, gain {g[0]:.1f} [{g[1]:.1f}, {g[2]:.1f}], Holm p {h:.2g}")
    print(B.round(1).to_string(), "\n", A.round(1).to_string())


if __name__ == "__main__":
    main()
