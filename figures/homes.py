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
from homes_report import lead, read  # noqa: E402

METHODS = {**WUHAN, "Trace tracking 2021": ("Trace tracking", "Trace '21", "zhu2021", "classical")}
COLOUR = {**COL, "Trace tracking 2021": "#0369A1"}
LENGTHS = (30, 60, 120, 300)
LIGHT = matplotlib.colors.ListedColormap(plt.get_cmap("YlGnBu")(np.linspace(0, .74, 256)))        # without the darkest blues
L = dict(zip(LENGTHS, "ABCD"))
RECENT = [m for m, v in METHODS.items() if v[3] == "recent"]


def shares(D):
    return D.pivot_table(index="base", columns="seconds", values="ok")


def main_figure(homes, T1, T2, out):
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 7.0), layout="constrained")
    a = ax[0, 0]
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
    for a, T, t in ((ax[0, 1], T1, "(b) First test"), (ax[1, 0], T2, "(c) Second test")):
        P = shares(T)
        for m in METHODS:
            a.plot(range(4), P.loc[m, list(LENGTHS)], marker="o", ms=2.6, lw=.9, color=COLOUR[m], ls="--" if METHODS[m][3] == "classical" else "-", alpha=.8, label=METHODS[m][1])
        own = "Ours" if "Ours (tones)" not in P.index else "Ours (tones)"
        a.plot(range(4), P.loc[own, list(LENGTHS)], "o-", ms=5, lw=2.2, color=RED, label="Proposed", zorder=5)
        a.set_xticks(range(4), LENGTHS)
        a.set(xlabel="Clip length (s)", ylabel="Correct clips (%)", ylim=(-3, 105))
        a.grid(axis="y", color="#E5E7EB", lw=.6)
        a.set_title(t)
    h, l = ax[0, 1].get_legend_handles_labels()
    fig.legend([h[-1], *h[:-1]], [l[-1], *l[:-1]], ncol=5, fontsize=10.2, loc="outside upper center", handlelength=1.8, columnspacing=1.2)
    a = ax[1, 1]
    both = pd.concat([T1.assign(base=T1.base.replace("Ours", "Ours (tones)")), T2[T2.base != "Ours"]])
    P = both[both.seconds == 60].pivot_table(index="recorder", columns="base", values="ok")
    x = np.arange(len(P))
    for i, r in enumerate(P.index):
        v = P.loc[r, list(METHODS)].astype(float)
        a.plot([i, i], [v.min(), v.max()], color="#CBD5E1", lw=5, solid_capstyle="butt", zorder=1)
        a.plot([i] * len(v), v, "_", color="#64748B", ms=7, mew=.8, zorder=2)
    a.plot(x, P["Ours (tones)"], "o", color=RED, ms=6, mec="k", mew=.5, zorder=4)
    a.plot([], [], "o", color=RED, ms=6, mec="k", mew=.5, label="Proposed")
    a.plot([], [], "_", color="#64748B", ms=7, mew=.8, label="Compared methods")
    a.legend(loc="lower center", bbox_to_anchor=(.5, -.36), ncol=2, handletextpad=.2, columnspacing=1)
    a.set_xticks(x, P.index)
    for q in (1.5, 3.5, 5.5):
        a.axvline(q, color="#E5E7EB", lw=.8)
    a.set(xlabel="Test recorder", ylabel="Correct clips (%)", ylim=(-3, 105))
    a.set_title("(d) 60 s, both tests")
    fig.savefig(out)
    plt.close(fig)
    return P


def beat_figure(homes, out):
    """Loudness of 18-24 kHz around 100 Hz in two homes, and what hearing it changes on the development recordings."""
    q = np.load(f"{homes}/beat_example.npz")
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 3.0), layout="constrained", width_ratios=[1, 1, 1.05])
    win = 160                                                          # 40 s at 4 Hz
    for a, k, t in ((ax[0], "mains", "(a) Mains, recorder 2"), (ax[1], "own", "(b) Own, recorder 6")):
        z, f = q[k], q[k + "_grid"]
        n = 1 + (len(z) - win) // 20
        S = np.stack([np.abs(np.fft.fftshift(np.fft.fft(z[i * 20:i * 20 + win] * np.hanning(win), 1600))) for i in range(n)])
        fr = np.fft.fftshift(np.fft.fftfreq(1600, .25)) * 1e3
        s = np.abs(fr) <= 200
        S = S[:, s] / S[:, s].max(1, keepdims=True)
        t0 = (np.arange(n) * 20 + win / 2) / 240
        a.pcolormesh(t0, fr[s], S.T, cmap="Greys", shading="nearest", rasterized=True)
        a.plot(np.arange(len(f)) / 60, 1e3 * f, color=RED, lw=1.1)
        a.set(ylim=(-200, 200), xlim=(t0[0], 30), xlabel="Time (min)")
        a.set_title(t)
    ax[0].set_ylabel("Beat $-$ 100 Hz (mHz)")
    v = pd.read_csv(f"{homes}/beats_dev.csv")
    P = v[v.seconds == 60].pivot_table(index="recorder", columns="method", values="ok")
    a, x = ax[2], np.arange(len(P))
    a.bar(x - .19, P["tones"], .36, color="#94A3B8", ec="k", lw=.5, label="Tones")
    a.bar(x + .19, P["tones and beats"], .36, color=RED, ec="k", lw=.5, label="Tones and beats")
    a.set_xticks(x, P.index)
    a.set(ylim=(0, 158), yticks=[0, 25, 50, 75, 100], xlabel="Recorder", ylabel="Correct clips (%)")
    a.legend(loc="upper center", frameon=False, handlelength=1.2)
    a.set_title("(c) Effect, 60 s clips")
    fig.savefig(out)
    plt.close(fig)
    return v.pivot_table(index="method", columns="seconds", values="ok")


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


def gain_figure(test, T1, T2, out, sec=60):
    """Gain of the proposed method over every compared one on real recordings, clips of 60 s, 95% bootstrap intervals."""
    from compare import base
    W = pd.read_csv(test)
    W = W[(W.seconds == sec) & (W.period == "true")]
    W = W.assign(ok=100.0 * (W.error.abs() <= 3), base=np.where(W.method == "Ours", "Ours (tones)", W.method.map(base)))
    G = W.pivot_table(index=["day", "recording", "clip"], columns="base", values="ok")
    rng = np.random.default_rng(0)
    res = {}
    for m in METHODS:
        q = (G["Ours (tones)"] - G[m]).groupby("day").agg(["sum", "size"]).values
        s = q[rng.integers(0, len(q), (5000, len(q)))].sum(1)
        res[m] = [(q[:, 0].sum() / q[:, 1].sum(), *np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])),
                  lead(T1.assign(base=T1.base.replace("Ours", "Ours (tones)")), sec, "Ours (tones)", m), lead(T2, sec, "Ours (tones)", m)]
    order = sorted(res, key=lambda m: np.mean([v[0] for v in res[m]]))
    fig, a = plt.subplots(figsize=(7.16, 3.7), layout="constrained")
    for j, (l, c) in enumerate((("China", "#4472C4"), ("Belgian homes, first test", "#E15759"), ("Belgian homes, second test", "#59A14F"))):
        v = np.array([res[m][j] for m in order])
        a.bar(np.arange(len(order)) + (j - 1) * .27, v[:, 0], .27, color=c, ec="k", lw=.5, label=l, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw=dict(lw=.8, capsize=1.6))
    a.set_xticks(range(len(order)), [METHODS[m][1] for m in order], rotation=35, ha="right", rotation_mode="anchor")
    a.grid(axis="y", color="#E5E7EB", lw=.6)
    a.set_axisbelow(True)
    a.set(ylabel="Gain of proposed (points)", xlim=(-.6, len(order) - .4), ylim=(0, None))
    fig.legend(ncol=3, loc="outside upper center")
    fig.savefig(out)
    plt.close(fig)
    print("smallest lower limit of a gain at 60 s:", {l: round(min(res[m][j][1] for m in res), 1) for j, l in enumerate(("China", "first", "second"))})


def table(P1, P2, path):
    pub = [m for m in METHODS]
    P = pd.concat([P1[list(LENGTHS)], P2[list(LENGTHS)]], axis=1, keys=(1, 2))
    order = {c: sorted(P.loc[["Ours (tones)", *pub], c].dropna().round(1).unique())[::-1] for c in P.columns}

    def cell(m, c):
        if m not in P.index or not np.isfinite(P.loc[m, c]):
            return "--"
        v = round(P.loc[m, c], 1)
        extra = m.startswith("Ours") and m != "Ours (tones)"
        return f"{v:.1f}" if extra else f"\\textbf{{{v:.1f}}}" if v == order[c][0] else f"\\underline{{{v:.1f}}}" if v == order[c][1] else f"{v:.1f}"
    row = lambda name, year, m: f"{name} & {year} & " + " & ".join(cell(m, c) for c in P.columns) + r" \\"
    w = [row(r"\textbf{ICE (proposed)}", "--", "Ours (tones)"), row(r"\quad unknown recorder", "--", "Ours, unknown recorder"),
         row(r"\quad with loudness beats", "--", "Ours"), r"\midrule", r"\multicolumn{10}{@{}l}{\textit{Methods of 2022--2026}} \\"]
    for g, t in (("recent", None), ("classical", r"\multicolumn{10}{@{}l}{\textit{Classical reference}} \\")):
        if t:
            w.append(t)
        w += [row(f"{v[0]}~\\cite{{{v[2]}}}", m[-4:], m) for m, v in METHODS.items() if v[3] == g]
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
    T1, T2 = read(a.homes, "test"), read(a.homes, "test2")
    each = main_figure(a.homes, T1, T2, f"{a.out}/figures/homes.png")
    gain_figure(a.test, T1, T2, f"{a.out}/figures/gain.png")
    if a.raw:
        raw_figure(*a.raw, f"{a.out}/figures/data.png", a.gsm)
    dev = beat_figure(a.homes, f"{a.out}/figures/beat.png")
    P1, P2 = shares(T1).rename(index={"Ours": "Ours (tones)"}), shares(T2)
    table(P1, P2, f"{a.out}/tab_homes.tex")
    settings_table(f"{a.homes}/settings.json", f"{a.out}/tab_settings_homes.tex", [str(s) for s in LENGTHS], METHODS)
    N = {}
    for tag, T, P in (("ha", T1.assign(base=T1.base.replace("Ours", "Ours (tones)")), P1), ("hb", T2, P2)):
        for s in LENGTHS:
            k = L[s]
            N[f"{tag}Ours{k}"], N[f"{tag}N{k}"] = P.loc["Ours (tones)", s], int(T[(T.seconds == s) & (T.base == "Ours (tones)")].shape[0])
            for g, group in (("Best", list(METHODS)), ("Rec", RECENT), ("Ctl", [m for m in P.index if m.startswith("Strengthened")])):
                b = P.loc[group, s].idxmax()
                N[f"{tag}{g}{k}"] = P.loc[b, s]
                if g == "Best":
                    N[f"{tag}Name{k}"] = METHODS[b][0]
                if g != "Rec":
                    N[f"{tag}{'Gain' if g == 'Best' else 'CtlGain'}{k}"], N[f"{tag}{'Low' if g == 'Best' else 'CtlLow'}{k}"], N[f"{tag}{'High' if g == 'Best' else 'CtlHigh'}{k}"] = lead(T, s, "Ours (tones)", b)
            if np.isfinite(P.loc["Ours, unknown recorder"].get(s, np.nan)):
                b = P.loc[list(METHODS), s].idxmax()
                N[f"{tag}Unk{k}"] = P.loc["Ours, unknown recorder", s]
                N[f"{tag}UnkGain{k}"], N[f"{tag}UnkLow{k}"], N[f"{tag}UnkHigh{k}"] = lead(T, s, "Ours, unknown recorder", b)
        # is the lead over every single method secure?
        low = {(m, s): lead(T, s, "Ours (tones)", m)[1] for m in METHODS for s in LENGTHS}
        N[f"{tag}Secure"], N[f"{tag}Pairs"] = int(sum(v > 0 for v in low.values())), len(low)
    for s in LENGTHS:
        N[f"beatGain{L[s]}"], N[f"beatLow{L[s]}"], N[f"beatHigh{L[s]}"] = lead(T2, s, "Ours", "Ours (tones)")
    v = pd.read_csv(f"{a.homes}/beats_dev.csv")
    v = v[(v.seconds == 60) & (v.recorder == 1)].groupby("method").ok.mean()
    N["beatDevTones"], N["beatDevBeats"] = f"{v['tones']:.0f}", f"{v['tones and beats']:.0f}"
    N["haN"], N["hbN"] = int((T1.base == "Ours").sum()), int((T2.base == "Ours").sum())
    o = pd.DataFrame(json.load(open(f"{a.homes}/offsets.json")))
    N["hClearAll"], N["hClearTest"], N["hClearTotal"] = int((o.margin >= 8).sum()), int(((o.margin >= 8) & (o.recorder >= 7)).sum()), len(o)
    f = lambda v: v if isinstance(v, (str, int)) else (f"{v:.1f}" if v >= 0 else f"$-${-v:.1f}")
    open(f"{a.out}/numbers_homes.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{f(v)}}}\n" for k, v in N.items()))
    print(open(f"{a.out}/numbers_homes.tex").read())
    print(each[["Ours (tones)"]].round(1).T.to_string(), each[list(METHODS)].max(axis=1).round(1).to_dict())
    print(dev.round(1).to_string())


if __name__ == "__main__":
    main()
