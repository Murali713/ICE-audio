"""Every number quoted in the text of the paper, as LaTeX commands, read from the saved outputs."""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from implied_clock import method  # noqa: E402
from report import best_statistic, cllr, decisions, load, logistic, paired, rates, times  # noqa: E402
from results import CLASSIC, METHODS, RECENT, SETS, per_recording  # noqa: E402

L = {30: "A", 60: "B", 120: "C"}
G = {"China": "cn", "US West": "us", "France": "fr", "Russia": "ru", "Sweden": "se"}


def eleven_days(D, names):
    """Correct times when the claimed day is not known: the best score over the true day, two wrong days and eight rival days."""
    q = D[D.name.isin(names)]
    q = q.loc[q.groupby(["name", "seconds", "recording", "clip"]).score.idxmax()]
    ok = (q.period.astype(str).str.lower() == "true") & (q.error.abs() <= 3)
    return 100 * ok.groupby([q.name, q.seconds]).mean().unstack()


def harder(D, work, M):
    N, f1 = {}, lambda v: f"{v:.1f}"
    T, U = D["China"], "Ours, unknown recorder"
    days = T[T.name == U].groupby(["seconds", "recording", "clip"]).size().min()
    W = eleven_days(T, ["Ours", *M] + ([U] if days > 1 else []))
    print("eleven days\n", W.round(1).sort_values(60, ascending=False).to_string())
    qd, qt = decisions(D["dev"]), decisions(T)
    for s, l in L.items():
        N[f"wkOurs{l}"], N[f"wkBest{l}"], N[f"wkName{l}"] = f1(W.loc["Ours", s]), f1(W.loc[M, s].max()), METHODS[W.loc[M, s].idxmax()][0]
        if days > 1:
            N[f"wkUnk{l}"] = f1(W.loc[U, s])
            z, zd = qt[(qt.name == U) & (qt.seconds == s)], qd[(qd.name == U) & (qd.seconds == s)]
            for far, e in ((.05, "Five"), (.01, "One")):
                N[f"unkMat{e}{l}"] = f1(rates(z, "clock", far=far)["accept"])
                if len(zd):
                    x = rates(z, "clock", threshold=rates(zd, "clock", far=far)["threshold"])
                    print("unknown recorder, decision", s, far, "accept", N[f"unkMat{e}{l}"], "threshold from development:", round(x["accept"], 1), "false", round(x["false"], 2))
    for g, k in (("China", "cn"),):
        d = times(D[g])
        for s, l in L.items():
            e = d[d.seconds == s]
            p = 100 * e.groupby("name").ok.mean()
            x = paired(e, U, p[M].idxmax())
            N[f"{k}UnkGain{l}"], N[f"{k}UnkLow{l}"], N[f"{k}UnkHigh{l}"] = f1(x[0]), f1(x[1]), f1(x[2])
            print("unknown recorder against best", g, s, round(p[U], 1), round(p[M].max(), 1), [round(v, 1) for v in x[:3]])
    from results import CODECS
    name = dict(mp3="Mp", aac="Aa", opus16="Ov", phone="Ph", gsm="Gs")
    for c in list(CODECS)[1:]:
        f = f"{work}/audio_{c}.csv.gz"
        if os.path.exists(f):
            d = times(load(f))
            p = 100 * d.groupby(["name", "seconds"]).ok.mean().unstack()
            for s, l in L.items():
                b = p.loc[M, s]
                x = paired(d[d.seconds == s], "Ours", b.idxmax())
                N[f"cx{name[c]}Ours{l}"], N[f"cx{name[c]}Best{l}"] = f1(p.loc["Ours", s]), f1(b.max())
                print("codec", c, s, "ours", f1(p.loc["Ours", s]), "best", b.idxmax(), f1(b.max()), "gain", [round(v, 1) for v in x[:3]])
    f = f"{work}/loss_check.csv.gz"
    if os.path.exists(f):
        c = pd.read_csv(f)
        d = c[c.energy_true > 30]
        m = 1 - (d.energy_wrong - 1) / (d.energy_true - 1)
        N["lossCorr"], N["lossPairs"], N["lossClips"] = f"{np.corrcoef(d.predicted, m)[0, 1]:.2f}", f"{len(d)}", str(d.groupby(["recording", "seconds", "clip"]).ngroups)
        N["lossGap"] = f1(100 * np.median(np.abs(m - d.predicted)))
        q = 100 * c.groupby(["seconds", "h"]).predicted.median()
        N["lossMedTwo"], N["lossMedTen"], N["lossMedTwenty"] = f1(q[60, 2]), f1(q[60, 10]), f1(q[60, 20])
        N["lossMedTwoA"], N["lossMedTwentyA"] = f1(q[30, 2]), f1(q[30, 20])
        print("loss check", {k: v for k, v in N.items() if k.startswith("loss")}, "above bound", int((c.exact > c.bound + 1e-9).sum()), "of", len(c))
    return N


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", default="work")
    a.add_argument("--wrong", default="saved_run/implied_wrong_times.csv")
    a.add_argument("--out", default="paper")
    a = a.parse_args()
    N, f1 = {}, lambda v: f"{v:.1f}"
    D = {g: load(f"{a.work}/{f}.csv.gz") for g, f in {**SETS, "dev": "dev"}.items()}
    M = [m for m in METHODS if m in set(D["China"].name)]
    N["nmethods"], N["nrecent"] = len(M), {11: "eleven", 12: "twelve"}.get(sum(m in RECENT for m in M), sum(m in RECENT for m in M))
    lost = []
    for g, k in G.items():
        d = times(D[g])
        p = 100 * d.groupby(["name", "seconds"]).ok.mean().unstack()
        for s, l in L.items():
            r, c = p.loc[[m for m in RECENT if m in M], s], p.loc[CLASSIC, s]
            best = pd.concat([r, c]).idxmax()
            x = paired(d[d.seconds == s], "Ours", best)
            N[f"{k}Ours{l}"], N[f"{k}Rec{l}"], N[f"{k}RecName{l}"] = f1(p.loc["Ours", s]), f1(r.max()), METHODS[r.idxmax()][0]
            if "Ours, unknown recorder" in p.index:
                N[f"{k}Unk{l}"] = f1(p.loc["Ours, unknown recorder", s])
            N[f"{k}Best{l}"], N[f"{k}BestName{l}"] = f1(max(r.max(), c.max())), METHODS[best][0]
            N[f"{k}Cls{l}"], N[f"{k}Gain{l}"], N[f"{k}Low{l}"], N[f"{k}High{l}"] = f1(c.max()), f1(x[0]), f1(x[1]), f1(x[2])
            print(g, s, "ours", round(p.loc["Ours", s], 1), "best", best, round(p.loc[best, s], 1), "gain", [round(v, 1) for v in x[:3]], "sign p", round(x[5], 4))
            if x[1] <= 0:
                lost.append((g, s))
        for s, l in L.items():
            ctl = [n for n in p.index if n.startswith("Strengthened")]
            if ctl:
                N[f"{k}Ctl{l}"] = f1(p.loc[ctl, s].max())
    print("time: interval includes zero:", lost)
    R = per_recording(times(D["China"]))
    N["meanOurs"] = f1(R["Ours"].mean())
    W = pd.read_csv(a.wrong)
    w = W.groupby(["grid", "seconds"]).poly_ppm.median()
    N["wrongLow"], N["wrongHigh"] = f"{w.min():.0f}", f"{w.max():.0f}"
    b = W[(W.grid == "China") & (W.seconds == 60)].best_ms.median() * 1e-3
    N["cnbest"] = f"{b * 1e6:.0f}"
    N["lossTwo"], N["lossTwenty"] = f"{100 * (2 * np.pi * 50 * 2 * b) ** 2:.1f}", f"{100 * (2 * np.pi * 50 * 20 * b) ** 2:.0f}"
    for s, l in L.items():
        v = W[W.seconds == s].groupby("grid").best_ms.median() * 1e3
        N[f"wbLow{l}"], N[f"wbHigh{l}"] = f"{v.min():.0f}", f"{v.max():.0f}"
        N[f"wwLow{l}"], N[f"wwHigh{l}"] = f"{w.xs(s, level=1).min():.0f}", f"{w.xs(s, level=1).max():.0f}"
    t = times(pd.concat([D["dev"], D["China"]]))
    t = t[(t.name == "Ours") & t.ok].groupby("seconds").wobble.median()
    for s, l in L.items():
        N[f"tw{l}"] = f1(t[s])
        N[f"ratio{l}"] = f"{w.xs(s, level=1).min() / t[s]:.0f}"
    qd = decisions(D["dev"])
    thr = {}
    for s in L:
        for far in (.05, .01):
            thr[s, far] = rates(qd[(qd.name == "Ours") & (qd.seconds == s)], "clock", far=far)["threshold"]
    N["calA"], N["calB"], N["calE"] = (t % v for t, v in zip(("%.2f", "$%.2f$", "%.4f"), method.CALIBRATION))
    false = []
    for g, k in (("China", "cn"),):
        q = decisions(D[g])
        for s, l in L.items():
            for far, e in ((.05, "Five"), (.01, "One")):
                z = q[(q.name == "Ours") & (q.seconds == s)]
                N[f"{k}Mat{e}{l}"] = f1(rates(z, "clock", far=far)["accept"])
                fx = rates(z, "clock", threshold=thr[s, far])
                false.append((g, s, far, fx["false"], fx["accept"]))
                o, u = {}, {}
                for m in M:
                    d_, t_ = qd[(qd.name == m) & (qd.seconds == s)], q[(q.name == m) & (q.seconds == s)]
                    st = best_statistic(d_)
                    o[m], u[m] = rates(t_, st, far=far)["accept"], cllr(logistic(d_[st], d_.y)(t_[st]), t_.y)
                o, u = pd.Series(o), pd.Series(u)
                N[f"{k}Cllr{l}"], N[f"{k}CllrOth{l}"], N[f"{k}CllrName{l}"] = f"{cllr(method.ImpliedClock.calibrate(z['clock'].values), z.y):.2f}", f"{u.min():.2f}", METHODS[u.idxmin()][0]
                N[f"{k}Oth{e}{l}"], N[f"{k}OthName{e}{l}"] = f1(o.max()), METHODS[o.idxmax()][0]
                print("match", g, s, far, "ours", N[f"{k}Mat{e}{l}"], "best", o.idxmax(), f1(o.max()), "Cllr", N[f"{k}Cllr{l}"], N[f"{k}CllrOth{l}"], N[f"{k}CllrName{l}"])
    F = pd.DataFrame(false, columns=["grid", "s", "far", "false", "accept"])
    for far, e in ((.05, "Five"), (.01, "One")):
        N[f"falseLow{e}"], N[f"falseHigh{e}"] = f1(F[F.far == far].false.min()), f1(F[F.far == far].false.max())
    print(F.round(2).to_string())
    N.update(harder(D, a.work, M))
    N["rhorange"], N["nrho"], N["nharm"] = r"$10^{-4}$ to $10^{1.5}$", "ten", "20"
    if os.path.exists(f"{a.work}/runtime.txt"):
        N["timeA"], N["timeB"], N["timeC"] = open(f"{a.work}/runtime.txt").read().split()
    with open(f"{a.out}/numbers.tex", "w") as f:
        for k, v in N.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


if __name__ == "__main__":
    main()
