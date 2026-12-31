"""Figures 1, 4, 5, 6 and 7 from the stored results (no data, no GPU). Figure 3: generators.py; Figure 2: figure2_architecture.tex (TikZ).

    PYTHONPATH=. python paper/figures/make_figures.py [figure numbers]      -> paper/figures/out/figure*.pdf

Fonts: Linux Biolinum (package "libertine" of TeX Live) if it is installed, the default font of matplotlib otherwise."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Rectangle
from scipy.stats import studentized_range

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / "tables"), str(HERE.parent / "rowscores")]
from common import PARTS, RESULT, datasets as results, draws, runs, table2, three
from rules import STORE, calibrated, datasets as stored
from table2_main import head_gain

OUT = HERE / "out"
for f in ("LinBiolinum_R.otf", "LinBiolinum_RB.otf", "LinBiolinum_RI.otf"):
    for p in Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/libertine").glob(f):
        fm.fontManager.addfont(str(p))
FONT = "Linux Biolinum O" if any(f.name == "Linux Biolinum O" for f in fm.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6, "hatch.linewidth": .9,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
BLUE, GREEN, ORANGE = "#1f6fd1", "#0a9a76", "#ee6a24"        # encoder, neighbour score, both
LORANGE, GREY, LGREY, INK, MUTED = "#f7b48f", "#8d939b", "#c9cdd2", "#1a1a1a", "#5c5c5c"


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None}); plt.close(fig); print("wrote", OUT / f"{name}.pdf")


def training_changes():
    """change of mean AUROC against the backbone alone, with 95% intervals (Table 3a, pooled): prior enrichment, joint, union, frozen"""
    own, own0 = (results(RESULT.replace("{f}", "reglean-encoder"), s) for s in (None, [0]))
    T = {"Our encoder": [(runs(["jxa_s0"]), own), (runs(["joint-jx"]), own), (runs(["reglean-encoder+lf10dr"], [0]), own0), (results(RESULT.replace("{f}", "reglean")), own)]}
    for t, n in (("bb", "FoMo-0D"), ("bo", "OutFormer-L4")):
        T[n] = [(runs(three(f"{t}_{a}")), runs(three(f"{t}_i"))) for a in ("ii_x", "iv_x", "v_u", "iii_r")]
    D = {n: [(x.auroc - y.auroc).dropna() for x, y in v] for n, v in T.items()}
    return {n: [(d.mean(), *np.percentile(draws(d), [2.5, 97.5])) for d in v] for n, v in D.items()}


def figure1():
    W, H = 7.0, 2.62; fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    head = lambda x, l, t: fig.text(x / W, (H - 0.03) / H, f"({l}) {t}", fontsize=9, fontweight="bold", va="top", color=INK)
    # (a) one public dataset: every test row by its two calibrated scores
    head(0.02, "a", "Each score catches outliers\nthe other misses")
    ax = box(0.22, 1.07, 1.78, 1.16)
    d = next(d for _, _, name, d in stored() if name == "public__HospitalPayment"); an = d["y"] == 1
    squash = lambda v: np.sign(v) * np.log1p(np.abs(v))                   # compresses the long tails for display
    g, l = calibrated(d)[:2]; tg, tl = np.quantile(g[~an], .95), np.quantile(l[~an], .95)
    G, L, TG, TL = squash(g), squash(l), squash(tg), squash(tl)
    x1, y1, x0, y0 = G.max() + .25, L.max() + .42, np.quantile(G, .002) - .2, np.quantile(L, .002) - .2
    ax.add_patch(Rectangle((TG, y0), x1 - TG, TL - y0, color=BLUE, alpha=.10, lw=0))
    ax.add_patch(Rectangle((x0, TL), TG - x0, y1 - TL, color=GREEN, alpha=.12, lw=0))
    ax.add_patch(Rectangle((TG, TL), x1 - TG, y1 - TL, color=ORANGE, alpha=.12, lw=0))
    ax.scatter(G[~an], L[~an], s=2.2, c=LGREY, lw=0, rasterized=True, zorder=2)
    for m, c, mk in ((an & (g > tg) & (l <= tl), BLUE, "s"), (an & (l > tl) & (g <= tg), GREEN, "D"),
                     (an & (g > tg) & (l > tl), ORANGE, "o"), (an & (g <= tg) & (l <= tl), INK, "x")):
        ax.scatter(G[m], L[m], s=9 if mk != "x" else 7, c=c, marker=mk, lw=0.7 if mk == "x" else 0, zorder=3)
    ax.axvline(TG, color=INK, lw=.6, ls=(0, (3, 2))); ax.axhline(TL, color=INK, lw=.6, ls=(0, (3, 2)))
    ax.text(x0 + .06, y1 - .06, "only neighbours", fontsize=7.2, va="top", color="#067257", fontweight="bold")
    ax.text(x1 - .05, y1 - .06, "both", fontsize=7.2, va="top", ha="right", color="#b8460c", fontweight="bold")
    ax.text(x1 - .05, y0 + .08, "only\nencoder", fontsize=7.2, va="bottom", ha="right", color="#1654a3", fontweight="bold", linespacing=.95)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("encoder score →", labelpad=2); ax.set_ylabel("neighbour score →", labelpad=2)
    # below: all datasets, recall at the same false-positive rate (low_false_positives.py)
    Q = 100 * pd.read_csv(STORE / "low_false_positives.csv").mean(numeric_only=True)
    fig.text(.22 / W, .80 / H, "outliers caught at 5% false positives", fontsize=7.6, va="center", color=INK, fontweight="bold")
    ax = box(0.22, 0.20, 1.78, 0.53); ax.axis("off")
    for y0, lab, a, b, c in ((2, "encoder", Q.shared, Q.only_encoder, BLUE), (1, "neighbours", Q.shared, Q.only_neighbour, GREEN), (0, "sum of both scores", 0, Q.recall_sum, ORANGE)):
        ax.barh(y0, a, color="#dfe2e6", height=.8, lw=0); ax.barh(y0, b, left=a, color=c, height=.8, lw=0)
        ax.text(1, y0 - .04, lab, fontsize=7.4, va="center", color=INK if a else "white", fontweight="normal" if a else "bold")
        ax.text(a + b + .8, y0 - .04, f"{a + b:.0f}%", fontsize=7.8, va="center", fontweight="bold")
    ax.set_xlim(0, 51); ax.set_ylim(-.5, 2.5)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c, lw=0) for c in ("#dfe2e6", BLUE, GREEN)]
    fig.legend([hs[0], (hs[1], hs[2])], ["both scores flag", "only this score flags"], loc="lower left", bbox_to_anchor=(.10 / W, .0), ncol=2, fontsize=7.2, handlelength=.9, handleheight=.7,
               handletextpad=.4, columnspacing=.9, borderaxespad=0, borderpad=0, handler_map={tuple: HandlerTuple(ndivide=None, pad=.15)})
    # (b) how the evidence enters
    head(2.28, "b", "Separate scores beat added\ntraining data and a shared loss")
    ax = box(2.66, 0.36, 1.94, 1.36); T = training_changes()
    C, HT = (LGREY, GREY, LORANGE, ORANGE), ("", "....", "/////", "")
    for i, v in enumerate(T.values()):
        for k, (mu, lo, hi) in enumerate(v):
            x = i + (k - 1.5) * .215 + (.02 if k > 1 else -.02)
            ax.bar(x, mu, .20, color=C[k], lw=0, hatch=HT[k], edgecolor="white"); ax.plot([x, x], [lo, hi], color=INK, lw=.7)
            if k > 1:
                ax.text(i + .245 + (.015 if k == 3 else -.015), hi + .0008, f"{mu:+.3f}".replace("0.", "."), ha="left" if k == 3 else "right", va="bottom", fontsize=7.2, fontweight="bold" if k == 3 else "normal")
    ax.axhline(0, color=INK, lw=.6); ax.set_xticks(range(3), T.keys()); ax.tick_params(axis="x", length=0, pad=3)
    ax.set_ylim(-.0155, .0545); ax.set_xlim(-.55, 2.62); ax.set_yticks([-.01, 0, .02, .04], ["−.01", "0", "+.02", "+.04"]); ax.set_ylabel("change in mean AUROC", labelpad=2)
    hs = [plt.Rectangle((0, 0), 1, 1, facecolor=c, lw=0, hatch=h, edgecolor="white") for c, h in zip(C, HT)]
    ax.legend(hs, ["added to pretraining data", "joint training, shared loss", "separate, untrained", "separate, learned head"],
              loc="lower left", bbox_to_anchor=(-.19, 1.03), ncol=2, fontsize=7.4, handlelength=.9, handleheight=.8, labelspacing=.3, columnspacing=1.0, handletextpad=.45, borderaxespad=0)
    # (c) the head on every detector
    head(4.84, "c", "Our 74-parameter head raises\nmean AUROC of all 12 detectors")
    ax = box(5.50, 0.36, 1.48, 1.84); P = head_gain().sort_values("alone")
    for i, (det, r) in enumerate(P.iterrows()):
        own = det == "Our encoder"
        ax.plot([r.alone, r["head"]], [i, i], lw=1.6, color=LORANGE, zorder=1)
        ax.scatter(r.alone, i, s=17, c=BLUE if own else GREY, lw=0, zorder=3)
        ax.scatter(r["head"], i, s=55 if own else 17, c=ORANGE, marker="*" if own else "o", lw=0, zorder=4)
        ax.text(r["head"] + (.012 if own else .009), i, f"{r['head'] - r.alone:+.3f}".replace("0.", "."), fontsize=7, va="center", fontweight="bold" if own else "normal")
    ax.set_yticks(range(len(P)), P.index); ax.tick_params(axis="y", length=0, pad=2); ax.get_yticklabels()[list(P.index).index("Our encoder")].set_fontweight("bold")
    ax.set_xlim(.60, .835); ax.set_ylim(-.6, 11.6); ax.set_xticks([.6, .65, .7, .75, .8], [".60", ".65", ".70", ".75", ".80"]); ax.set_xlabel("mean AUROC", labelpad=2)
    for y, c, t in ((10.0, GREY, "alone"), (9.0, ORANGE, "with the head")):
        ax.scatter(.612, y, s=17, c=c, lw=0); ax.text(.621, y, t, fontsize=7.4, va="center")
    ax.scatter(.612, 8.0, s=50, c=ORANGE, marker="*", lw=0); ax.text(.621, 8.0, f"ReGlean, {P.loc['Our encoder', 'head']:.3f}".replace("0.", "."), fontsize=7.4, va="center")
    save(fig, "figure1_overview")


def figure4():
    """Learned minus fixed neighbour term at the same untrained fusion rule. Upper rows: simultaneous 95% intervals over the 42 contrasts
    of paper/rowscores/report.py (critical value 3.17); lower rows: the sum on two groups of datasets, bootstrap 95% intervals."""
    D = pd.read_csv(STORE / "rules.csv.gz"); D = D[D.scope == "all"]
    P = {c: D.pivot_table(index=["bench", "unit"], columns="rule", values=c) for c in ("auroc", "p1")}
    S = pd.read_csv(STORE / "local_share.csv").groupby(["bench", "unit"]).share.mean().reindex(P["p1"].index).to_numpy()
    rows = [("max", None), ("noisy-OR", None), ("sum", None), ("over 5% local", S > .05), ("other datasets", S <= .05)]
    ys = [5.2, 4.2, 3.2, 1.0, 0.0]; W, H = 3.33, 1.52; fig = plt.figure(figsize=(W, H))
    for k, (c, x, w, lim, tk, tl, lab, title) in enumerate((("auroc", .84, 1.12, (-.0062, .0062), [-.005, 0, .005], ["−.005", "0", "+.005"], "change in AUROC", "(a) Whole ranking"),
                                                            ("p1", 2.08, 1.20, (-.8, 4.1), [0, 1, 2, 3], ["0", "+1", "+2", "+3"], "change in precision (points)", "(b) Top 1% of rows"))):
        ax = fig.add_axes([x / W, .36 / H, w / W, .93 / H]); m = 100 if c == "p1" else 1
        ax.axhspan(-.6, 1.6, color="#f3f4f5", lw=0, zorder=-2); ax.axvline(0, color=INK, lw=.7, zorder=0)
        for y, (n, group) in zip(ys, rows):
            f = n if group is None else "sum"; v = m * (P[c][f"learned, {f}"] - P[c][f"fixed, {f}"]).to_numpy(); v = v if group is None else v[group]
            bs, mu = draws(v), v.mean(); lo, hi = (mu - 3.17 * bs.std(), mu + 3.17 * bs.std()) if group is None else np.percentile(bs, [2.5, 97.5])
            ax.plot([lo, hi], [y, y], color=ORANGE, lw=1.5); ax.scatter(mu, y, s=26, c=ORANGE, lw=0, zorder=3)
            if k == 1: ax.text(4.1, y, f"{mu:+.1f}", fontsize=7.6, ha="right", va="center", fontweight="bold")
        ax.set_xlim(*lim); ax.set_ylim(-.6, 5.9); ax.set_yticks([] if k else ys, [] if k else [r[0] for r in rows]); ax.tick_params(axis="y", length=0, pad=3)
        ax.set_xticks(tk, tl); ax.set_xlabel(lab, labelpad=1.5); fig.text(x / W, 1.38 / H, title, fontsize=8.2, fontweight="bold", va="center")
        if k == 0: ax.text(-.04, 2.05, "sum, by dataset:", transform=ax.get_yaxis_transform(), fontsize=7.2, color=MUTED, va="center", ha="right")
    save(fig, "figure4_learning")


def figure5():
    T = json.loads((HERE / "ablation_contamination.json").read_text())["ablation"]
    groups = (("Neighbour input", ("no density ratio", "no distance", "5 neighbours", "20 neighbours")), ("Head", ("not monotone", "uniform neighbour weights")),
              ("Calibration", ("no calibration", "mean and SD")), ("Fusion", ("max", "linear")))
    W, H = 7.0, 2.45; fig = plt.figure(figsize=(W, H)); starts, y = [], 0
    for _, rows in groups:
        starts.append(y); y += len(rows) + .7
    for j, b in enumerate(("ADBench", "OddBench", "OvRBench", "DensBench")):
        ax = fig.add_axes([(2.18 + j * 1.21) / W, .40 / H, 1.10 / W, 1.82 / H]); lim = (-.0185, .0065) if j < 3 else (-.047, .0165)
        for y0, (g, rows) in zip(starts, groups):
            for i, lab in enumerate(rows):
                mu, lo, hi = T[lab][b]; yy = y0 + i; clear = lo > 0 or hi < 0; c = ("#39424e" if mu < 0 else "#6a4ce2") if clear else "#a9aeb5"
                ax.barh(yy, mu, .62, color=c, alpha=.35 if clear else .3, lw=0); ax.plot([lo, hi], [yy, yy], color=c, lw=1.1); ax.scatter(mu, yy, s=11, c=c, lw=0, zorder=3)
                if j == 0: ax.text(-.0215, yy, "none" if lab == "no calibration" else lab, ha="right", va="center", fontsize=7.8)
            if j == 0: ax.text(-.0665, y0 + (len(rows) - 1) / 2, g, ha="left", va="center", fontsize=8, fontweight="bold")
        ax.axvline(0, color=INK, lw=.7); ax.set_xlim(*lim); ax.set_ylim(y - 1.1, -.6); ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_xticks([-.01, 0] if j < 3 else [-.03, 0], ["−.01", "0"] if j < 3 else ["−.03", "0"]); ax.set_title(b, fontsize=8.4, fontweight="bold", pad=3)
    fig.text((2.18 + 2.37) / W, .04 / H, "AUROC of the variant minus ReGlean (95% interval)", ha="center", fontsize=8)
    save(fig, "figure5_ablation")


def figure6():
    A, _ = table2(); A = A.drop(columns=list(PARTS)); rk = A.round(3).rank(axis=1, ascending=False).mean().sort_values(ascending=False)
    k, n = A.shape[1], len(A); cd = studentized_range.ppf(.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n)); best = rk.iloc[-1]
    fig = plt.figure(figsize=(3.33, 2.0)); ax = fig.add_axes([.72 / 3.33, .37 / 2, 2.48 / 3.33, 1.6 / 2])
    ax.axvspan(best, best + cd, color=ORANGE, alpha=.16, lw=0); ax.text(7.15, 12.45, "shaded: within the critical\ndifference of ReGlean", fontsize=7.2, va="center", color=MUTED)
    for i, (m, r) in enumerate(rk.items()):
        c = ORANGE if m == "ReGlean" else BLUE if m in ("TACTIC", "OutFormer", "FoMo-0D") else GREY
        ax.plot([4, r], [i, i], color=c, lw=1.4, alpha=.45); ax.scatter(r, i, s=17, c=c, lw=0, zorder=3); ax.text(r + (.3 if i == 12 else .18), i, f"{r:.2f}", fontsize=7, va="center")
    ax.set_yticks(range(k), rk.index, fontsize=7.4); ax.get_yticklabels()[-1].set_fontweight("bold"); ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlim(4, 11.2); ax.set_ylim(-.6, k - .3); ax.set_xticks([4, 6, 8, 10]); ax.set_xlabel("average rank of AUROC (lower is better)", labelpad=2)
    save(fig, "figure6_ranks")


def figure7():
    D = json.loads((HERE / "ablation_contamination.json").read_text())["contamination"]; x = D.pop("share of outliers in the context (%)")
    style = {"ReGlean": (ORANGE, "-", "o", -.013), "encoder": (BLUE, "-", "s", .014), "neighbour score": (GREEN, "-", "D", -.009),
             "kNN": (INK, (0, (3, 1.5)), "^", .0005), "LOF": (GREY, (0, (3, 1.5)), "v", .008)}
    fig = plt.figure(figsize=(3.33, 1.75)); ax = fig.add_axes([.42 / 3.33, .39 / 1.75, 2.06 / 3.33, 1.31 / 1.75])
    for lab, v in D.items():
        c, ls, mk, dy = style[lab]; own = lab == "ReGlean"
        ax.plot(x, v, color=c, ls=ls, marker=mk, ms=3.6, lw=1.6 if own else 1.1, zorder=5 if own else 3); ax.text(10.35, v[-1] + dy, lab, color=c, va="center", fontsize=7.8, fontweight="bold" if own else "normal")
    ax.set_xticks(x, [f"{i}%" for i in x]); ax.set_xlabel("outliers among the context rows", labelpad=2); ax.set_ylabel("mean AUROC", labelpad=2); ax.set_xlim(-.3, 10.3)
    ax.set_yticks([.6, .65, .7, .75, .8], [".60", ".65", ".70", ".75", ".80"])
    save(fig, "figure7_contamination")


if __name__ == "__main__":
    for i in sys.argv[1:] or "14567":
        globals()[f"figure{i}"]()
