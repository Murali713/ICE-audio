"""Block diagrams for the paper, drawn with real traces from one development recording (figone.pkl)."""
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
from scipy.signal import spectrogram

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 10.2, "font.weight": "bold", "savefig.dpi": 400, "pdf.fonttype": 42, "axes.linewidth": .6})
BLUE, TEAL, PURPLE, RED, GREY, GOLD, GREEN, INK = "#1D4E9E", "#0F766E", "#5B3FA0", "#C62828", "#4B5563", "#B45309", "#15803D", "#111827"
FILL = {BLUE: "#E3ECFA", TEAL: "#DDF3F0", PURPLE: "#ECE6F9", RED: "#FBE4E2", GREY: "#F1F2F4", GOLD: "#FDF0DC", GREEN: "#DDF1E1", INK: "#FFF7DC"}


class Canvas:
    def __init__(s, w, h, k=1.0):
        """w, h: size in drawing units; the figure is k times taller, so that the text fits."""
        s.w, s.h, s.k = w, h, k
        s.fig = plt.figure(figsize=(w, h * k))
        s.ax = s.fig.add_axes([0, 0, 1, 1])
        s.ax.set(xlim=(0, w), ylim=(0, h))
        s.ax.axis("off")

    def box(s, x, y, w, h, title, color, draw=None, fs=10.2):
        """Box with its lower left corner at (x, y): a short label on top, a small drawing below."""
        s.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.05", fc=FILL[color], ec=color, lw=1.1, zorder=2))
        top = .24 / s.k if title else .04
        if title:
            s.ax.text(x + w / 2, y + h - .135 / s.k, title, ha="center", va="center", fontsize=fs, color=color, zorder=4)
        if draw:
            a = s.fig.add_axes([(x + .06) / s.w, (y + .05) / s.h, (w - .12) / s.w, (h - top - .08) / s.h], zorder=5)
            a.axis("off")
            a.patch.set_alpha(0)
            draw(a)

    def arrow(s, *pts, color="k", ls="-", lw=1.1, head=True):
        for p, q in zip(pts[:-2], pts[1:-1]):
            s.ax.plot(*zip(p, q), color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=3)
        s.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if head else "-", mutation_scale=8, shrinkA=0, shrinkB=0, color=color, lw=lw, ls=ls, zorder=3))

    def text(s, x, y, t, color="k", fs=10.2, **k):
        s.ax.text(x, y, t, color=color, fontsize=fs, **{**dict(ha="center", va="center", zorder=6), **k})

    def times(s, x, y, color="k"):
        s.ax.add_patch(Ellipse((x, y), .2, .2 / s.k, fc="w", ec=color, lw=1.1, zorder=4))
        s.ax.plot([x - .045, x + .045], [y - .045 / s.k, y + .045 / s.k], color=color, lw=1.1, zorder=5)
        s.ax.plot([x - .045, x + .045], [y + .045 / s.k, y - .045 / s.k], color=color, lw=1.1, zorder=5)

    def mark(s, x, y, good, r=.07):
        P = [[(x - r, y), (x - r / 4, y - r * .8), (x + r, y + r)]] if good else [[(x - r, y - r), (x + r, y + r)], [(x - r, y + r), (x + r, y - r)]]
        for p in P:
            s.ax.plot(*zip(*p), color="#15803D" if good else RED, lw=2.2, solid_capstyle="round", zorder=5)

    def group(s, x, y, w, h, title, color, at=.1):
        s.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.08", fc="none", ec=color, lw=1, ls=(0, (4, 2)), zorder=1))
        s.ax.text(x + at, y + h, title, color=color, fontsize=10.2, va="center", ha="left", bbox=dict(fc="w", ec="none", pad=1.5), zorder=6)


def norm(v):
    v = np.asarray(v, float)
    return (v - v.min()) / (np.ptp(v) + 1e-12)


def drawings(D):
    j, z, h = D["j"], D["z"], list(D["h"])
    a8 = D["a8"]
    sec = 60
    ref = D["f"][j * 4: (j + sec) * 4]
    g = {}

    def wave(a):
        a.plot(a8[4000:4600], color=BLUE, lw=.6)

    def harmonics(a):
        for q, k in enumerate((2, 6, 10, 14)):
            v = np.real(z[k - 1] * np.exp(2j * np.pi * .05 * np.arange(z.shape[1]) / 4))
            m = np.quantile(np.abs(v), .97)
            a.plot(v.clip(-m, m) / m * .42 - q, color=BLUE, lw=.8)
            a.text(-8, -q, ("2", "6", "10", "14")[q], fontsize=10.2, color=BLUE, ha="right", va="center")
        a.set_xlim(-46, 240)

    def grid(a):
        f = D["f"][: 86400 * 4 // 4 * 4]
        s = f[: len(f) // 240 * 240].reshape(-1, 240).mean(1)
        a.plot(s, color=TEAL, lw=.6)

    def gridclip(a):
        p = np.cumsum(ref)
        a.plot(norm(p - np.linspace(p[0], p[-1], len(p))), color=TEAL, lw=1.2)

    def spec(a):
        f, t, S = spectrogram(a8, 800, nperseg=1600, noverlap=1200)
        m = (f > 60) & (f < 340)
        a.imshow(np.log(S[m] + 1e-12), aspect="auto", origin="lower", cmap="Blues", vmin=np.quantile(np.log(S[m]), .3), vmax=np.quantile(np.log(S[m]), .999))

    def track(a, y=None, c=BLUE):
        a.plot(D["single"] if y is None else y, color=c, lw=1)

    def compare(a, y=None, w="tr"):
        y = D["single"] if y is None else y
        r = D[w][j: j + len(y)]
        a.plot(y - np.mean(y), color=BLUE, lw=.9)
        a.plot(r - r.mean(), color=TEAL, lw=1.2)

    def net(a, PURPLE=PURPLE):
        n = [3, 4, 4, 2]
        P = [[(x, (i - (m - 1) / 2) / 4) for i in range(m)] for x, m in enumerate(n)]
        for A, B in zip(P, P[1:]):
            for p in A:
                for q in B:
                    a.plot(*zip(p, q), color=PURPLE, lw=.35)
        for A in P:
            a.scatter(*zip(*A), s=11, fc="w", ec=PURPLE, lw=.8, zorder=3)
        a.set(xlim=(-.3, 3.3), ylim=(-.5, .5))

    def clock(a, both=True, dots=True):
        t = np.arange(len(D["ct"]))
        a.axhline(0, color="#9CA3AF", lw=.5)
        if both:
            a.plot(t, D["cw"], color=GREY, lw=1.1)
        a.plot(t, D["ct"], color=RED, lw=1.5)
        a.set_ylim(-.75, .75)

    def day(a):
        y = D["y"].astype(float)
        y = np.where(y < -1e29, np.nan, y)
        n = len(y) // 120 * 120
        a.plot(np.nanmax(y[:n].reshape(-1, 120), 1), color=GREY, lw=.5)
        a.plot([j / 120], [y[j]], "o", color=RED, ms=3.5, clip_on=False)

    g.update(wave=wave, harmonics=harmonics, grid=grid, gridclip=gridclip, spec=spec, track=track, compare=compare, net=net, clock=clock, day=day)
    return g


def recorder(c, x, y, k=1.0, color=INK):
    """A small voice recorder."""
    c.ax.add_patch(FancyBboxPatch((x - .1 * k, y - .2 * k / c.k), .2 * k, .4 * k / c.k, boxstyle=f"round,pad=0,rounding_size={.035 * k}", fc="#374151", ec=color, lw=.9, zorder=6))
    c.ax.add_patch(FancyBboxPatch((x - .07 * k, y + .02 * k / c.k), .14 * k, .11 * k / c.k, boxstyle="square,pad=0", fc="#BFE3F5", ec="none", zorder=7))
    c.ax.plot(x + np.linspace(-.06, .06, 40) * k, y + (.075 * k + .035 * k * np.sin(np.linspace(0, 14, 40)) * np.hanning(40)) / c.k, color=BLUE, lw=.7, zorder=8)
    c.ax.add_patch(Ellipse((x, y - .09 * k / c.k), .09 * k, .09 * k / c.k, fc=RED, ec="w", lw=.6, zorder=7))
    for d in (-1, 1):
        c.ax.add_patch(Ellipse((x + d * .055 * k, y + .225 * k / c.k), .07 * k, .07 * k / c.k, fc="#9CA3AF", ec=color, lw=.7, zorder=5))


def pylon(c, x, y, k=1.0, color=TEAL):
    """A small transmission tower."""
    P = [[(-.12, -.2), (-.03, .1), (0, .22), (.03, .1), (.12, -.2)], [(-.14, .08), (.14, .08)], [(-.1, .15), (.1, .15)], [(-.095, -.12), (.06, 0)], [(.095, -.12), (-.06, 0)], [(-.095, -.12), (.095, -.12)], [(-.14, .08), (-.14, .04)], [(.14, .08), (.14, .04)]]
    for p in P:
        q = np.array(p) * k
        c.ax.plot(x + q[:, 0], y + q[:, 1] / c.k, color=color, lw=1.1, solid_joinstyle="round", zorder=7)


def three_ways(D, out):
    c, g = Canvas(7.16, 3.3, 1.3), drawings(D)
    W, H = 1.02, .74
    X = [.08, 1.5, 2.92, 4.34, 5.98]
    rows = [
        (2.36, "(a) Frequency matching", BLUE, [("Filter", g["harmonics"]), ("Frequency", g["track"]), ("Compare", g["compare"])], "noisy", False),
        (1.22, "(b) Trained network", GOLD, [("Spectrum", g["spec"]), ("Network", lambda a: g["net"](a, GOLD)), ("Compare", lambda a: g["compare"](a, D["net"], "tr16"))], "needs data", False),
        (.08, "(c) Proposed (ICE)", GREEN, [("Harmonics", g["harmonics"]), ("Grid wave", g["gridclip"]), ("Implied clock", g["clock"])], "steady: true", True)]
    for y, title, col, boxes, verdict, good in rows:
        c.text(.08, y + H + .12, title, col, 10.5, ha="left")
        c.box(X[0], y, W, H, None, INK, lambda a: (a.plot(np.arange(420), D["a8"][4000:4420], color=BLUE, lw=.6), a.set_xlim(-230, 430)))
        recorder(c, X[0] + .2, y + H / 2 - .02, 1.35)
        for x, (t, d) in zip(X[1:], boxes):
            c.box(x, y, W, H, t, col, d)
        c.arrow((X[0] + W, y + H / 2), (X[1], y + H / 2))
        for a, b in zip(X[1:3], X[2:4]):
            c.arrow((a + W, y + H / 2), (b, y + H / 2), color=col)
        c.arrow((X[3] + W, y + H / 2), (X[4], y + H / 2), color=col)
        v = GREEN if good else RED
        c.ax.add_patch(FancyBboxPatch((X[4], y + .17), 1.08, .4, boxstyle="round,pad=0,rounding_size=.05", fc=FILL[v], ec=v, lw=1.1, zorder=2))
        c.mark(X[4] + .14, y + H / 2, good, .055)
        c.text(X[4] + .62, y + H / 2, verdict, v, 10.5)
    c.fig.savefig(out)
    return c.fig


def pipeline(D, out):
    c, g = Canvas(7.16, 4.2, 1.3), drawings(D)
    R = D["R"]
    R = R[R["clip"] == D["clip"]]
    true = R[R.period == "true"].iloc[0]
    D["rival"] = R[R.period == "rival"].same.values
    # inputs
    c.text(.68, 4.08, "Disputed clip", INK, 10.5)
    c.box(.08, 1.42, 1.2, 2.54, None, INK)
    recorder(c, .3, 3.62, 1.35)
    a = c.fig.add_axes([.5 / c.w, 3.36 / c.h, .72 / c.w, .52 / c.h], zorder=6)
    a.plot(D["a8"][4000:4500], color=BLUE, lw=.6), a.axis("off")
    for q, h in enumerate((2, 6, 10, 14)):
        y = 3.05 - .42 * q
        c.text(.24, y, rf"$z_{{{h}}}$", BLUE, 10.5)
        a = c.fig.add_axes([.42 / c.w, (y - .15) / c.h, .8 / c.w, .3 / c.h], zorder=6)
        v = np.real(D["z"][h - 1] * np.exp(2j * np.pi * .05 * np.arange(240) / 4))
        m = np.quantile(np.abs(v), .97)
        a.plot(v.clip(-m, m), color=BLUE, lw=.9), a.axis("off")
    c.box(.08, .08, 1.2, 1.0, "Grid log", TEAL, fs=10.2)
    pylon(c, .31, .46, 1.15)
    a = c.fig.add_axes([.5 / c.w, .2 / c.h, .74 / c.w, .55 / c.h], zorder=6)
    g["grid"](a), a.axis("off")
    # M1
    c.group(1.52, 2.42, 2.3, 1.56, "Phase matching (M1)", BLUE)
    ym = 3.2
    c.arrow((1.28, ym), (1.7, ym), color=BLUE)
    c.times(1.8, ym, BLUE)

    def blocks(a):
        v = np.log(1 / D["noise"])[::3]
        a.imshow(v - v.mean(1, keepdims=True), aspect="auto", cmap="Blues", interpolation="nearest")

    c.box(2.08, 2.72, .78, .96, "3 s blocks", BLUE, blocks)
    c.arrow((1.9, ym), (2.08, ym), color=BLUE)
    c.ax.add_patch(Ellipse((3.35, ym), .28, .28 / c.k, fc="w", ec=BLUE, lw=1.1, zorder=4))
    c.text(3.35, ym, r"$\Sigma$", BLUE, 11)
    c.arrow((2.86, ym), (3.21, ym), color=BLUE)
    c.text(3.04, ym + .13, r"$c_{hb}$", BLUE, 10.5)
    a = c.fig.add_axes([3.12 / c.w, 2.55 / c.h, .46 / c.w, .26 / c.h], zorder=5)
    w = (1 / D["noise"]).mean(0)
    a.bar(range(len(w)), w, color=BLUE, width=.8), a.axis("off")
    c.arrow((3.35, 2.84), (3.35, ym - .14 / c.k), color=BLUE)
    c.text(3.6, 2.92, r"$1/\sigma^2$", BLUE, 10.5)
    # grid wave
    c.arrow((1.28, .82), (1.4, .82), (1.4, 2.26), (1.8, 2.26), (1.8, ym - .1 / c.k), color=TEAL)
    c.text(2.12, 2.56, "φ(τ′+t)", TEAL, 10.5, fontstyle="italic")
    # M2
    c.group(4.1, 2.42, 2.98, 1.56, "Evidence of a steady clock (M2)", PURPLE)
    c.arrow((3.49, ym), (4.22, ym), color=PURPLE)
    c.text(3.96, ym + .13, r"$G_h$", PURPLE, 10.5)

    def lanes(a):
        t = np.linspace(0, 1, 50)
        for s in np.linspace(-1, 1, 7):
            on = abs(s - 1 / 3) < .01
            a.plot(t, s * t, color=RED if on else "#A897DD", lw=1.7 if on else .9)

    def strengths(a):
        x = np.linspace(0, 1, 100)
        for m, col in ((.18, "#DCCBF3"), (.38, "#C3AEE8"), (.58, "#A78BDA"), (.78, "#8B6CC9")):
            a.fill_between(x, np.exp(-((x - m) / .1) ** 2), color=col, alpha=.8, lw=0)

    def noises(a):
        r = np.random.default_rng(3)
        for q, (y, k) in enumerate(((.8, .05), (.5, .11), (.2, .2))):
            a.plot(np.linspace(.04, .96, 60), y + k * r.normal(size=60).clip(-1.6, 1.6) * .6, color=("#8B6CC9", "#A78BDA", "#C3AEE8")[q], lw=.8)
        a.set(xlim=(0, 1), ylim=(-.1, 1.05))

    for x, t, d in ((4.22, r"Clock $\delta$", lanes), (5.18, r"Strength $\rho$", strengths), (6.14, r"Noise $v_h$", noises)):
        c.box(x, 2.72, .8, .96, t, PURPLE, d)
    c.arrow((5.02, ym), (5.18, ym), color=PURPLE)
    c.arrow((5.98, ym), (6.14, ym), color=PURPLE)
    # M3
    c.group(5.3, .08, 1.78, 1.92, "Day search (M3)", RED)
    c.arrow((6.57, 2.72), (6.57, 1.72), color=RED)
    c.text(6.83, 2.2, "E(τ′)", RED, 10.5, fontstyle="italic")
    for k in (2, 1):
        c.ax.add_patch(FancyBboxPatch((5.46 + .07 * k, .28 + .07 * k), 1.34, 1.3, boxstyle="round,pad=0,rounding_size=.05", fc="#F3F4F6", ec=GREY, lw=.9, zorder=2 - .1 * k))
    c.box(5.46, .28, 1.34, 1.3, "Claimed day", RED, g["day"])
    c.text(6.13, .18, "8 rival days behind", GREY, 10.2)
    c.arrow((5.9, 1.72), (5.9, 2.2), (1.4, 2.2), color=GREY, ls=(0, (3, 2)), lw=.9)
    c.text(3.4, 2.2, "next second τ′", GREY, 10.5, bbox=dict(fc="w", ec="none", pad=1))
    # M4
    c.group(1.52, .08, 3.6, 1.92, "Decision (M4)", GREEN)
    yl = 1.12

    def rivals(a):
        v = np.r_[true.same, D["rival"]]
        v = v - v.min() + 6
        a.bar(range(9), v, color=[RED] + ["#B6BCC6"] * 8, width=.72)
        a.set_ylim(0, v.max() * 1.05)

    def widths(a):
        x = np.linspace(-1, 1, 200)
        a.fill_between(x, .42 * np.exp(-(x / .5) ** 2 / 2), color="#9FD8CF", lw=0)
        a.fill_between(x, np.exp(-(x / .07) ** 2 / 2), color="#F2A7A7", lw=0)
        a.text(-.12, .93, "clock", color=RED, fontsize=10.2, ha="right", va="center")
        a.text(.36, .55, "grid", color=TEAL, fontsize=10.2, ha="left", va="center")
        a.set(xlim=(-1, 1), ylim=(-.03, 1.1))

    def gauge(a):
        t = np.linspace(np.pi, 0, 61)
        cm = plt.get_cmap("RdYlGn")
        for p, q in zip(t[:-1], t[1:]):
            a.fill([np.cos(p), np.cos(q), .6 * np.cos(q), .6 * np.cos(p)], [np.sin(p), np.sin(q), .6 * np.sin(q), .6 * np.sin(p)], color=cm(1 - p / np.pi), lw=0)
        a.annotate("", (.62, .62), (0, 0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.6))
        a.plot(0, 0, "o", color="k", ms=4)
        a.set(xlim=(-1.05, 1.05), ylim=(-.12, 1.05), aspect="equal")

    c.box(4.18, .56, .82, 1.12, "Implied", PURPLE, g["clock"])
    c.box(3.2, .56, .84, 1.12, "Variation", TEAL, widths)
    c.box(2.4, .56, .66, 1.12, "Rivals", GREY, rivals)
    c.box(1.6, .56, .66, 1.12, "ln LR", GREEN, gauge)
    c.arrow((5.46, yl), (5.0, yl), color=RED)
    c.text(5.2, yl + .13, r"$\hat\tau$", RED, 10.5)
    c.arrow((4.18, yl), (4.04, yl), color=GREEN)
    c.arrow((3.2, yl), (3.06, yl), color=GREEN)
    c.arrow((2.4, yl), (2.26, yl), color=GREEN)
    c.arrow((5.46, .42), (2.73, .42), (2.73, .56), color=GREY, ls=(0, (3, 2)), lw=.9)
    c.arrow((1.93, .56), (1.93, .36), color=GREEN)
    c.mark(1.72, .25, True, .055)
    c.text(1.93, .25, "yes", GREEN, 10.5)
    c.mark(2.24, .25, False, .05)
    c.text(2.43, .25, "no", RED, 10.5)
    c.fig.savefig(out)
    return c.fig


def key_idea(D, out):
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.7), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    y = np.where(D["y"] < -1e29, np.nan, D["y"].astype(float))
    n = len(y) // 60 * 60
    a = ax[0]
    a.plot(np.arange(n // 60) / 60, np.nanmax(y[:n].reshape(-1, 60), 1) - np.nanmax(y), color="#9CA3AF", lw=.6)
    a.plot(D["j"] / 3600, 0, "o", color=RED, ms=5)
    a.plot(D["j2"] / 3600, y[D["j2"]] - np.nanmax(y), "s", color="#111827", ms=4)
    a.annotate("true time", (D["j"] / 3600, 0), (-6, 3), textcoords="offset points", color=RED, va="center", ha="right")
    a.annotate("best wrong", (D["j2"] / 3600, y[D["j2"]] - np.nanmax(y)), (5, 3), textcoords="offset points", va="center")
    a.set(xlabel="Time of day (h)", ylabel="Evidence (nats)", xlim=(0, 24), xticks=range(0, 25, 6), ylim=(-520, 70), yticks=[0, -200, -400])
    a.set_title("(a) One day", loc="left", fontsize=10.2, fontweight="bold")
    for a, cur, dots, col, t in ((ax[1], "ct", "dt", RED, "(b) Clock, true time"), (ax[2], "cw", "dw", "#111827", "(c) Clock, wrong time")):
        a.axhline(0, color="#9CA3AF", lw=.6)
        a.plot(np.arange(len(D[cur])) + .5, D[cur], color=col, lw=1.8)
        a.plot(np.arange(len(D[dots])) * 5 + 2.5, D[dots], "o", color=col, ms=3, mfc="w")
        a.set(xlabel="Time in clip (s)", ylim=(min(-.5, D["cw"].min() * 1.08), .5), xlim=(0, 60), xticks=[0, 15, 30, 45, 60])
        a.set_title(t, loc="left", fontsize=10.2, fontweight="bold")
    ax[1].set_ylabel("Clock error (ms)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.xaxis.label.set_weight("bold"), a.yaxis.label.set_weight("bold")
    fig.savefig(out)
    return fig


if __name__ == "__main__":
    D = pickle.load(open(sys.argv[1], "rb"))
    three_ways(D, "fig1_three_ways.png")
    pipeline(D, "fig2_implied_clock.png")
    key_idea(D, "fig3_key_idea.png")
