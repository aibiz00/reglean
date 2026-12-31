"""Figure 3: two-dimensional draws of the training generators (reglean.gen.table with P = 2; training tables have 4-128
columns), ordered by the share of their outliers that the frozen encoder misses (checkpoints/reglean_stage2/probe.json: score
below the 95% quantile of held-out normals, 24 training-size tables). Normals grey, outliers orange; lines: regions that hold 50% and
95% of the normals (Gaussian KDE). dens_local: the inset enlarges the densest cluster. The structural generators need at least 32
columns and show only in relations between columns, so they are not drawn.

    PYTHONPATH=. python paper/figures/generators.py      -> paper/figures/out/figure3_generators.pdf"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from scipy.stats import gaussian_kde

import reglean.gen as gen

ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent / "out"
for f in ["LinBiolinum_R.otf", "LinBiolinum_RB.otf"]:
    for p in Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/libertine").glob(f):
        fm.fontManager.addfont(str(p))
FONT = "Linux Biolinum O" if any(f.name == "Linux Biolinum O" for f in fm.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 8, "axes.linewidth": 0.5, "pdf.fonttype": 42})
GREY, OUTL, INK, MUTED, LINE = "#b4bac1", "#d6451b", "#1a1a1a", "#5c5c5c", "#4a5a6e"
BLUE, GREEN = "#1f6fd1", "#0a9a76"
ROWS = ((("dens_local", "small clusters"), ("structure_scm", "causal model"), ("gmm", "Gaussian mixture"), ("dens_rel", "curved relation"), ("dens_mix", "mixed densities")),
        (("dens_wclust_r2", "clusters, strong cue"), ("dens_wgrad_r2", "varying noise, strong cue"), ("dens_diffuse", "diffuse"), ("dens_wclust_r0", "clusters, weak cue"), ("dens_wgrad_r0", "varying noise, weak cue")))
SEED = 3


def hdr(a, X, lim=None):
    k = gaussian_kde(X.T); (x0, x1), (y0, y1) = lim or (a.get_xlim(), a.get_ylim())
    gx, gy = np.meshgrid(np.linspace(x0, x1, 160), np.linspace(y0, y1, 160))
    a.contour(gx, gy, k(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape), levels=np.quantile(k(X.T), [0.05, 0.5]), colors=LINE, linewidths=(0.5, 0.8), zorder=4)


def main():
    OUT.mkdir(exist_ok=True)
    miss = {k: v["residual"] for k, v in json.loads((ROOT / "checkpoints/reglean_stage2/probe.json").read_text())["priors"].items()}
    W, H = 7.0, 2.72; fig = plt.figure(figsize=(W, H)); pw, ph, gx = 1.27, 0.86, 0.08
    for r, row in enumerate(ROWS):
        col = (BLUE, GREEN)[r]; yb = (1.44, 0.17)[r]
        fig.text(0.10 / W, (yb + ph / 2) / H, ("Stage 1", "Added in stage 2")[r], rotation=90, ha="center", va="center", fontsize=8.6, fontweight="bold", color=col)
        for c, (src, name) in enumerate(row):
            t = gen.table(src, 2, 1000, 60, SEED); X, A = t["X_in"], t["X_an"]
            a = fig.add_axes([(0.27 + c * (pw + gx)) / W, yb / H, pw / W, ph / H])
            a.scatter(*X.T, s=2.0, c=GREY, lw=0, rasterized=True, zorder=2); a.scatter(*A.T, s=9, c=OUTL, marker="^", lw=0, rasterized=True, zorder=5)
            if src == "dens_local":
                c0 = A.mean(0); rad = 1.3 * np.abs(A - c0).max(); near = np.abs(X - c0).max(1) < rad
                ins = a.inset_axes([0.53, 0.04, 0.44, 0.62])
                ins.scatter(*A.T, s=7, c=OUTL, marker="^", lw=0, rasterized=True, zorder=5); ins.scatter(*X[near].T, s=2, c=GREY, lw=0, rasterized=True, zorder=2)
                ins.set_xlim(c0[0] - rad, c0[0] + rad); ins.set_ylim(c0[1] - rad, c0[1] + rad); hdr(ins, X[near]); ins.set_xticks([]); ins.set_yticks([])
                a.indicate_inset_zoom(ins, edgecolor="#6b6b6b", lw=0.5)
            else:
                Z = np.r_[X, A]; pad = 0.05 * np.ptp(Z, 0)
                a.set_xlim(Z[:, 0].min() - pad[0], Z[:, 0].max() + pad[0]); a.set_ylim(Z[:, 1].min() - pad[1], Z[:, 1].max() + pad[1]); hdr(a, X)
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_color("#9a9fa6")
            m = 100 * miss[src]; print(src, round(m, 2))
            a.text(0, 1.045, name, transform=a.transAxes, fontsize=8, va="bottom")
            b = fig.add_axes([(0.27 + c * (pw + gx)) / W, (yb - 0.125) / H, pw / W, 0.085 / H]); b.axis("off"); b.set_xlim(0, 100); b.set_ylim(0, 1)
            b.barh(.5, 100, color="#eceef0", height=1, lw=0); b.barh(.5, m, color=OUTL, height=1, lw=0)
            b.text(m + 2.5 if m < 50 else 3, .46, f"{'<1' if m < 1 else round(m)}% missed", fontsize=7.4, va="center", color=INK if m < 50 else "white", fontweight="bold")
    y = (H - 0.075) / H
    for x, c, t, mk in ((0.33, GREY, "normal row", "o"), (1.17, OUTL, "outlier", "^")):
        fig.add_artist(plt.Line2D([x / W], [y], marker=mk, ms=4, ls="", color=c)); fig.text((x + .08) / W, y, t, fontsize=8, va="center")
    fig.add_artist(plt.Line2D([1.82 / W, 2.0 / W], [y, y], color=LINE, lw=.8)); fig.text(2.06 / W, y, "50% and 95% of the normal rows", fontsize=8, va="center")
    fig.patches.append(plt.Rectangle((4.10 / W, y - .018), .22 / W, .036, color=OUTL, lw=0, transform=fig.transFigure)); fig.text(4.38 / W, y, "share of outliers that the frozen encoder misses", fontsize=8, va="center")
    fig.savefig(OUT / "figure3_generators.pdf", dpi=300, metadata={"CreationDate": None, "Creator": None, "Producer": None}); print("wrote", OUT / "figure3_generators.pdf")


if __name__ == "__main__":
    main()
