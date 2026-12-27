"""Figures, table and numbers of the paper for the second dataset (The Sounds of Home).

    python figures/homes.py --homes saved_run/homes --out paper
"""
import argparse
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results import COL, GREEN, METHODS as WUHAN, RED, plt, settings_table  # noqa: E402
from homes_compare import DAYS, hour, nominal  # noqa: E402
from homes_report import claims, lead, read  # noqa: E402

METHODS = {**WUHAN, "Trace tracking 2021": ("Trace tracking", "Trace '21", "zhu2021", "classical")}
COLOUR = {**COL, "Trace tracking 2021": "#0369A1"}
LENGTHS = (30, 60, 120, 300)
LIGHT = matplotlib.colors.ListedColormap(plt.get_cmap("YlGnBu")(np.linspace(0, .74, 256)))        # without the darkest blues
L = dict(zip(LENGTHS, "ABCD"))
RECENT = [m for m, v in METHODS.items() if v[3] == "recent"]


def shares(D):
    return D.pivot_table(index="base", columns="seconds", values="ok")


def main_figure(homes, T, out):
    fig = plt.figure(figsize=(7.16, 6.9), layout="constrained")
    G = fig.add_gridspec(2, 6)
    a = fig.add_subplot(G[0, :3])
    start, clear = json.load(open(f"{homes}/true_start.json")), {(o["recorder"], o["day"]): o["margin"] >= 8 for o in json.load(open(f"{homes}/offsets.json"))}
    cm = plt.get_cmap("viridis")
    ends = sorted((start[f"{r:02d}_{DAYS[-1]}"], r) for r in range(1, 15))
    at = [v for v, _ in ends]                                  # spread the labels: at least 1.75 s apart
    for _ in range(200):
        for i in range(13):
            d = 1.75 - (at[i + 1] - at[i])
            if d > 0:
                at[i], at[i + 1] = at[i] - d / 2, at[i + 1] + d / 2
    at = {r: v for (_, r), v in zip(ends, at)}
    for r in range(1, 15):
        c = cm((r - 1) / 14)
        x, y = np.arange(7) + nominal(r) / 86400, np.array([start[f"{r:02d}_{d}"] for d in DAYS])
        k = np.array([clear[(r, d)] for d in DAYS])
        a.plot(x, y, color=c, lw=.8)
        a.plot(x[k], y[k], "o", ms=3, color=c)
        a.plot(x[~k], y[~k], "o", ms=3, mfc="w", mec=c)
        a.plot([x[-1] + .06, 6.42], [y[-1], at[r]], color="#94A3B8", lw=.5)
        a.text(6.46, at[r], f"{r}", fontsize=10.2, va="center", color="k")
    a.set(xlabel="Day (November 2023)", ylabel="Start vs. file name (s)", xlim=(.1, 7.0))
    a.set_xticks(np.arange(7) + .5, [str(16 + i) for i in range(7)])
    a.set_title("(a) True start of 14 recorders")
    a = fig.add_subplot(G[0, 3:])
    every = pd.concat(T.values())
    P = every[every.seconds == 60].pivot_table(index="recorder", columns="base", values="ok")
    x = np.arange(len(P))
    for i, r in enumerate(P.index):
        v = P.loc[r, list(METHODS)].astype(float)
        a.plot([i, i], [v.min(), v.max()], color="#CBD5E1", lw=5, solid_capstyle="butt", zorder=1)
        a.plot([i] * len(v), v, "_", color="#64748B", ms=7, mew=.8, zorder=2)
    a.plot(x, P["Ours"], "o", color=RED, ms=6, mec="k", mew=.5, zorder=4)
    a.set_xticks(x, P.index)
    for q in (1.5, 3.5, 5.5):
        a.axvline(q, color="#E5E7EB", lw=.8)
    a.set(xlabel="Test recorder", ylabel="Correct clips (%)", ylim=(-3, 105))
    a.set_title("(b) All tests, 60 s")
    for k, (t, D) in enumerate(T.items()):
        a = fig.add_subplot(G[1, 2 * k: 2 * k + 2])
        Q = shares(D)
        for m in METHODS:
            a.plot(range(4), Q.loc[m, list(LENGTHS)], marker="o", ms=2.6, lw=.9, color=COLOUR[m], ls="--" if METHODS[m][3] == "classical" else "-", alpha=.8, label=METHODS[m][1])
        a.plot(range(4), Q.loc["Ours", list(LENGTHS)], "o-", ms=5, lw=2.2, color=RED, label="Proposed", zorder=5)
        a.set_xticks(range(4), LENGTHS)
        a.set(ylim=(-3, 105))
        if k:
            a.set_yticklabels([])
        else:
            a.set_ylabel("Correct clips (%)")
            h, l = a.get_legend_handles_labels()
        if k == 1:
            a.set_xlabel("Clip length (s)")
        a.grid(axis="y", color="#E5E7EB", lw=.6)
        a.set_title(f"({'cde'[k]}) Test {t}")
    fig.legend([h[-1], *h[:-1]], [l[-1], *l[:-1]], ncol=4, fontsize=10.2, loc="outside lower center", handlelength=1.8, columnspacing=1.2)
    fig.savefig(out)
    plt.close(fig)
    return P


def raw_figure(work, homes, out, codec_wav=None):
    """Four real clips of 60 s: waveform, spectrogram and the hum at 100 and 300 Hz with the logged grid frequency."""
    import compare as C
    from scipy.signal import spectrogram
    from baselines.awhr import to_800
    from baselines.matchers import reference_track
    from homes_compare import clips
    from implied_clock import Clip, ImpliedClock
    from implied_clock.signals import FB, HARMONICS, baseband, read_wav
    W, sec, col = C.Work(work), 60, []
    i = 57
    k, day = W.clips(i, sec)[1], W.T.day[57]
    ppm = ImpliedClock(clocks=W.clocks(day)).locate(Clip(np.load(f"{work}/rec_{i:03d}.npy")[:, k:k + sec * FB]), W.reference(day))["ppm"]
    s0, ref = int(round(W.start(i, k))), reference_track(W.phase(day), 8)
    a8 = np.load(f"{work}/a800_{i:03d}.npy")
    col.append(("China", a8[k * 200:(k + sec * FB) * 200], np.load(f"{work}/rec_{i:03d}.npy")[:, k:k + sec * FB], ref[s0:s0 + sec] + ppm * 50e-6))
    if codec_wav:
        rate, x = read_wav(codec_wav)
        z = baseband(x[:len(x) // rate * rate], rate, 50.0 * HARMONICS)
        col.append(("China, GSM", to_800(x, rate)[k * 200:(k + sec * FB) * 200], z[:, k:k + sec * FB], ref[s0:s0 + sec] + ppm * 50e-6))
    start, clk = json.load(open(f"{homes}/true_start.json")), list(json.load(open(f"{homes}/clocks.json")).values())
    from implied_clock import Reference
    for r, d, n in ((7, "20231120", 0), (11, "20231120", 0)):          # typical clips: median number of successful compared methods
        q, p = np.load(f"{homes}/bb/{r:02d}_{d}_070000.npz"), np.load(f"{homes}/day_{d}.npy")
        k = clips(q["ok"], sec, r, d)[n]
        z = q["z"][:, k:k + sec * FB]
        e = ImpliedClock(clocks=clk).locate(Clip(z), Reference(p))
        s0 = int(round(nominal(r) + start[f"{r:02d}_{d}"] + k / FB))
        print("clip", r, d, "found", e["time"], "true", s0)
        col.append((f"Home {(r - 1) // 2 + 1}", to_800(q["a800"], 800)[k * 200:(k + sec * FB) * 200], z, reference_track(p, 8)[s0:s0 + sec] + e["ppm"] * 50e-6))
    m = len(col)
    fig, ax = plt.subplots(4, m, figsize=(7.16, 7.4), layout="constrained", height_ratios=[.75, 1, 1, 1])
    grid, n = np.arange(-.12, .1201, .002), 8 * FB
    L = "abcdefghijklmnopqrst"
    for c, (t, x, z, f) in enumerate(col):
        a = ax[0, c]
        a.plot(np.arange(len(x)) / 800, x / np.abs(x).max(), color="#1D4E9E" if c % 2 == 0 else RED, lw=.3)
        a.set(xlim=(0, sec), ylim=(-1, 1))
        a.set_title(f"({L[c]}) {t}")
        a = ax[1, c]
        fr, tt, S = spectrogram(x, 800, nperseg=1600, noverlap=1400)
        S = 10 * np.log10(S / np.quantile(S, .999) + 1e-9)
        im1 = a.imshow(S, aspect="auto", origin="lower", extent=(0, sec, 0, 400), cmap="YlOrRd", vmin=-45, vmax=0)
        a.set(yticks=[0, 200, 400])
        a.set_title(f"({L[m + c]}) STFT")
        for v, h in ((2, 2), (3, 6)):
            a = ax[v, c]
            F = np.stack([z[h - 1, s:s + n] for s in range(0, z.shape[1] - n + 1, FB)])
            P = np.abs((F * np.hanning(n)) @ np.exp(-2j * np.pi * h * np.outer(np.arange(n) / FB, grid))) ** 2
            P = 10 * np.log10(P / P.max(1, keepdims=True) + 1e-9)
            im2 = a.imshow(P.T, aspect="auto", origin="lower", extent=(4, 4 + len(P), -120, 120), cmap=LIGHT, vmin=-12, vmax=0)
            a.plot(np.arange(len(P)) + 4.5, f[:len(P)] * 1e3, color=RED, lw=1.8)
            a.set(ylim=(-120, 120), yticks=[-100, 0, 100])
            a.set_title(f"({L[v * m + c]}) Hum, {50 * h} Hz")
        ax[3, c].set_xlabel("Time (s)")
    for a in ax[:, 1:].flat:
        a.set_yticklabels([])
    for a in ax[:3].flat:
        a.set_xticklabels([])
    for a, l in zip(ax[:, 0], ("Amplitude", "Hz", "mHz at 50 Hz", "mHz at 50 Hz")):
        a.set_ylabel(l)
    fig.colorbar(im1, ax=ax[1, :], pad=.01, label="dB", ticks=[-40, -20, 0])
    fig.colorbar(im2, ax=ax[2:, :], pad=.01, label="dB", ticks=[-12, -6, 0], aspect=30)
    fig.savefig(out)
    plt.close(fig)


def gain_figure(test, T, out, sec=60):
    """Gain of the proposed method over every compared one on real recordings, clips of 60 s, 95% bootstrap intervals."""
    from compare import base
    W = pd.read_csv(test)
    W = W[(W.seconds == sec) & (W.period == "true")]
    W = W.assign(ok=100.0 * (W.error.abs() <= 3), base=W.method.map(base))
    G = W.pivot_table(index=["day", "recording", "clip"], columns="base", values="ok")
    rng = np.random.default_rng(0)
    res = {}
    for m in METHODS:
        q = (G["Ours"] - G[m]).groupby("day").agg(["sum", "size"]).values if m in G else None
        s = q[rng.integers(0, len(q), (5000, len(q)))].sum(1) if m in G else None
        own = (np.nan,) * 3 if q is None else (q[:, 0].sum() / q[:, 1].sum(), *np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5]))
        res[m] = [own, *(lead(D, sec, "Ours", m) for D in T.values())]
    order = sorted(res, key=lambda m: np.nanmean([v[0] for v in res[m]]))
    fig, a = plt.subplots(figsize=(7.16, 3.8), layout="constrained")
    for j, (l, c) in enumerate((("China", "#4472C4"), ("Homes, test A", "#E15759"), ("Homes, test B", "#59A14F"), ("Homes, test C", "#EDC948"))):
        v = np.array([res[m][j] for m in order])
        a.bar(np.arange(len(order)) + (j - 1.5) * .21, v[:, 0], .21, color=c, ec="k", lw=1.1, label=l, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw=dict(lw=.9, capsize=1.5))
    a.set_xticks(range(len(order)), [METHODS[m][1] for m in order], rotation=35, ha="right", rotation_mode="anchor")
    a.grid(axis="y", color="#E5E7EB", lw=.6)
    a.set_axisbelow(True)
    a.set(ylabel="Gain of proposed (points)", xlim=(-.6, len(order) - .4), ylim=(0, None))
    fig.legend(ncol=4, loc="outside upper center")
    fig.savefig(out)
    plt.close(fig)
    low = {l: round(np.nanmin([res[m][j][1] for m in res]), 1) for j, l in enumerate(("China", "A", "B", "C"))}
    print("smallest lower limit of a gain at 60 s:", low)
    return low


def table(P, path):
    """Twelve columns: 30, 60, 120 and 300 s in the tests A, B and C."""
    P = pd.concat({t: p[list(LENGTHS)] for t, p in P.items()}, axis=1)
    pool = ["Ours", *METHODS]
    order = {c: sorted(P.loc[pool, c].dropna().round(1).unique())[::-1] for c in P.columns}

    def cell(m, c):
        if m not in P.index or not np.isfinite(P.loc[m, c]):
            return "--"
        v = round(P.loc[m, c], 1)
        return f"{v:.1f}" if m not in pool else f"\\textbf{{{v:.1f}}}" if v == order[c][0] else f"\\underline{{{v:.1f}}}" if v == order[c][1] else f"{v:.1f}"
    row = lambda name, m: f"{name} & " + " & ".join(cell(m, c) for c in P.columns) + r" \\"
    w = [row(r"\textbf{ICE (proposed)}", "Ours"), row(r"\quad unknown recorder", "Ours, unknown recorder"), r"\midrule", r"\multicolumn{13}{@{}l}{\textit{Methods of 2022--2026}} \\"]
    for g, t in (("recent", None), ("classical", r"\multicolumn{13}{@{}l}{\textit{Classical reference}} \\")):
        if t:
            w.append(t)
        w += [row(f"{v[0]}~\\cite{{{v[2]}}}", m) for m, v in METHODS.items() if v[3] == g]
    open(path, "w").write("\n".join(w) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--homes", default="saved_run/homes")
    p.add_argument("--out", default="paper")
    p.add_argument("--test", default="saved_run/test.csv.gz", help="scores of the first dataset")
    p.add_argument("--raw", nargs=2, metavar=("WORK", "HOMES"), help="folders with the basebands: also draw the raw-data figure")
    p.add_argument("--gsm", help="recording 57 of the first dataset after the GSM channel (wav, 8 kHz)")
    a = p.parse_args()
    os.makedirs(f"{a.out}/figures", exist_ok=True)
    T = {"A": read(a.homes, "test"), "B": read(a.homes, "test2"), "C": read(a.homes, "test3")}
    each = main_figure(a.homes, T, f"{a.out}/figures/homes.png")
    low = gain_figure(a.test, T, f"{a.out}/figures/gain.png")
    if a.raw:
        raw_figure(*a.raw, f"{a.out}/figures/data.png", a.gsm)
    P = {t: shares(D) for t, D in T.items()}
    table(P, f"{a.out}/tab_homes.tex")
    settings_table(f"{a.homes}/settings.json", f"{a.out}/tab_settings_homes.tex", [str(s) for s in LENGTHS], METHODS)
    N = {"gainLow": min(low.values())}
    for t, D in T.items():
        tag, Q = f"h{t.lower()}", P[t]
        for s in LENGTHS:
            k = L[s]
            N[f"{tag}Ours{k}"], N[f"{tag}N{k}"] = Q.loc["Ours", s], int(D[(D.seconds == s) & (D.base == "Ours")].shape[0])
            for g, group in (("Best", list(METHODS)), ("Rec", RECENT), ("Ctl", [m for m in Q.index if m.startswith("Strengthened")])):
                b = Q.loc[group, s].idxmax()
                N[f"{tag}{g}{k}"] = Q.loc[b, s]
                if g == "Best":
                    N[f"{tag}Name{k}"] = METHODS[b][0]
                if g != "Rec":
                    n = "" if g == "Best" else "Ctl"
                    N[f"{tag}{n}Gain{k}"], N[f"{tag}{n}Low{k}"], N[f"{tag}{n}High{k}"] = lead(D, s, "Ours", b)
            if np.isfinite(Q.loc["Ours, unknown recorder"].get(s, np.nan)):
                b = Q.loc[list(METHODS), s].idxmax()
                N[f"{tag}Unk{k}"] = Q.loc["Ours, unknown recorder", s]
                N[f"{tag}UnkGain{k}"], N[f"{tag}UnkLow{k}"], N[f"{tag}UnkHigh{k}"] = lead(D, s, "Ours, unknown recorder", b)
        # is the lead over every single method secure?
        sure = {(m, s): lead(D, s, "Ours", m)[1] for m in METHODS for s in LENGTHS}
        N[f"{tag}Secure"], N[f"{tag}Pairs"], N[f"{tag}N"] = int(sum(v > 0 for v in sure.values())), len(sure), int((D.base == "Ours").sum())
        print("test", t, "gain not secure:", [k for k, v in sure.items() if v <= 0])
    o = pd.DataFrame(json.load(open(f"{a.homes}/offsets.json")))
    N["hClearAll"], N["hClearTest"], N["hClearTotal"] = int((o.margin >= 8).sum()), int(((o.margin >= 8) & (o.recorder >= 7)).sum()), len(o)
    f = lambda v: v if isinstance(v, (str, int)) else (f"{v:.1f}" if v >= 0 else f"$-${-v:.1f}")
    open(f"{a.out}/numbers_homes.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{f(v)}}}\n" for k, v in N.items()))
    decision_table(claims(a.homes), f"{a.out}/match_china.csv", f"{a.out}/tab_match.tex", f"{a.out}/numbers_match.tex")
    print(open(f"{a.out}/numbers_homes.tex").read())
    print(each[["Ours"]].round(1).T.to_string(), each[list(METHODS)].max(axis=1).round(1).to_dict())


def decision_table(c, china, path, numbers):
    """China and test C: accepted true matches at 1% and 5% false matches and the log-likelihood-ratio cost, 60 and 120 s."""
    H = c.pivot(index="method", columns="seconds")
    H.columns = [f"{k}_{s}" for k, s in H.columns]
    P = pd.concat({"China": pd.read_csv(china, index_col="method"), "Homes": H}, axis=1).reindex(["Ours", *METHODS])
    cols, f = [(g, f"{k}_{s}") for g in ("China", "Homes") for s in (60, 120) for k in ("accept_1pct", "accept_5pct", "cllr")], {}
    digits = lambda q: 2 if q[1].startswith("cllr") else 1
    rank = {q: (lambda v: v[:2] if digits(q) == 2 else v[::-1][:2])(np.unique(P[q].dropna().astype(float).round(digits(q)))) for q in cols}

    def cell(m, q):
        if not np.isfinite(P.loc[m, q]):
            return "--"
        t = f"{P.loc[m, q]:.{digits(q)}f}"
        return rf"\textbf{{{t}}}" if float(t) == rank[q][0] else rf"\underline{{{t}}}" if float(t) == rank[q][1] else t
    row = lambda name, m: f"{name} & " + " & ".join(cell(m, q) for q in cols) + r" \\"
    w = [row(r"\textbf{ICE (proposed)}", "Ours"), r"\midrule"] + [row(f"{v[0]}~\\cite{{{v[2]}}}", m) for m, v in METHODS.items()]
    open(path, "w").write("\n".join(w) + "\n")
    with open(numbers, "w") as f:
        for s, l in ((60, "B"), (120, "C")):
            for k, n in (("accept_1pct", "One"), ("accept_5pct", "Five"), ("cllr", "Cllr")):
                q = ("Homes", f"{k}_{s}")
                o = P[q].drop("Ours").dropna()
                b = o.idxmin() if k == "cllr" else o.idxmax()
                for x, v in (("Mat", f"{P.loc['Ours', q]:.{digits(q)}f}"), ("Oth", f"{o[b]:.{digits(q)}f}"), ("OthName", METHODS[b][0])):
                    f.write(f"\\newcommand{{\\hc{x}{n}{l}}}{{{v}}}\n")


if __name__ == "__main__":
    main()
