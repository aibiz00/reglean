"""Comprehensive benchmark table in the OutFormer (ICML 2026) Table 4 format: ReGlean (with stage 2, and the encoder alone) against OutFormer and the 11
baselines OutFormer compares with, on ADBench 57 + OddBench 690 + OvRBench 755, for AUROC and for AUPRC.

Per scope (All 1,502 / ADBench / OddBench / OvRBench) and metric, over the methods with results on every dataset of the scope:
  Avg. rank (+- sd), Winrate, rAUC, C_delta     as bench/leaderboard.py (metric rounded to 3 decimals)
  Elo        OutFormer Appx. E.4: initial 1000, K = 32; per dataset every pair of methods plays one match, a tie when the
             two scores differ by less than 0.5 percentage points. Elo depends on the order of the matches, so the
             ratings are averaged over 20 random dataset orders (seeded)
  W / L / T  share of datasets where the reference method (--ref) wins / loses / ties (|difference| < 0.0005) against the method
  perm. p    one-sided paired permutation test that the reference method is better (OutFormer Appx. E.4): statistic = sum of the
             per-dataset differences, ties dropped, 20,000 random sign flips; Holm-adjusted over the compared methods
  Wil. p     one-sided Wilcoxon signed-rank, Holm-adjusted
Methods without full coverage of a scope are listed under the table, not ranked. ReGlean is run here; every baseline is
cited from the OutFormer authors where they published per-dataset values (results/published/, marked †): ADBench from the
paper's appendix tables, OddBench / OvRBench from their MacrOData leaderboard. Only where nothing is published (DeepSVDD
on OddBench / OvRBench) the baseline is run here; DDPM has no OddBench / OvRBench values and is ranked on ADBench only;
ICL has none on OvRBench (the published OvRBench ICL column duplicates DTE-C, see results/published/README.md).
Our own baseline runs (runs/bench, results/) serve as reproduction checks (results/published/README.md).

    python -m bench.comprehensive --extra runs/bench            # to stdout
    python -m bench.comprehensive --extra runs/bench --write    # results/COMPREHENSIVE.md
    python -m bench.comprehensive --extra runs/bench --dens --write   # DensBench 352 (bench/densbench.py) -> results/DENSBENCH.md
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from bench.leaderboard import BENCHES, PARAMS, bold_best, load, md_row, multi
from reglean.paths import DATA, RESULTS

REF = "reglean"
COMP = ("reglean", "reglean-encoder", "outformer", "fomo0d", "tabpfn-od", "dte-np-grid", "knn-grid", "lof-grid", "iforest-grid",
        "dte-c", "icl", "ddpm", "goad", "deepsvdd")
NAMES = {"reglean": "ReGlean", "reglean-encoder": "ReGlean encoder", "outformer": "OutFormer", "fomo0d": "FoMo-0D", "tabpfn-od": "TabPFN-OD",
         "dte-np-grid": "DTE-NP", "knn-grid": "kNN", "lof-grid": "LOF", "iforest-grid": "IForest", "dte-c": "DTE-C",
         "icl": "ICL", "ddpm": "DDPM", "goad": "GOAD", "deepsvdd": "DeepSVDD"}
KIND = {"reglean": "foundation", "reglean-encoder": "foundation", "outformer": "foundation", "fomo0d": "foundation", "tabpfn-od": "foundation",
        "dte-c": "deep", "icl": "deep", "ddpm": "deep", "goad": "deep", "deepsvdd": "deep"}
SCOPES = (("All 1,502", BENCHES), ("ADBench 57", ("adbench",)), ("OddBench 690", ("oddbench",)), ("OvRBench 755", ("ovrbench",)))


def units(raw, bench, metric):
    f = raw.groupby("file").agg(v=(metric, "mean"), dataset=("dataset", "first"))
    return f.groupby("dataset").v.mean() if bench == "adbench" else f.v


EXPECTED = {"adbench": 57, "oddbench": 690, "ovrbench": 755}
PUBLISHED = RESULTS / "published"
# published file name of our grid methods (on ADBench the published kNN/LOF/IForest/DTE-NP are single default configs, as
# OutFormer reported them; on OddBench / OvRBench they are grid averages: kNN, DTE-NP match our runs per dataset)
PUB = {"knn-grid": "knn", "dte-np-grid": "dte-np", "lof-grid": "lof", "iforest-grid": "iforest"}


def matrix(R, benches, metric, P=None):
    """datasets x methods for the methods that cover every dataset of the scope, the incomplete ones, and the methods
    whose ADBench column comes from published values (P: published results, used only when our own run is incomplete)."""
    parts, used_pub = [], set()
    for b in benches:
        cols = {}
        for m in COMP:
            own = units(R[b][m], b, metric) if m in R.get(b, {}) else None
            pub = PUB.get(m, m) in P.get(b, {}) if P and not m.startswith("reglean") else False
            if pub:                                          # baselines: cite the OutFormer authors' values when they exist
                cols[m] = units(P[b][PUB.get(m, m)], b, metric)
                used_pub.add(m)
            elif own is not None:
                cols[m] = own
        T = pd.DataFrame(cols)
        parts.append(T.set_axis([f"{b}:{i}" for i in T.index]))
    A = pd.concat(parts)
    full = [m for m in COMP if m in A and A[m].notna().all()]
    return A[full], [m for m in COMP if m not in full], used_pub & set(full)


def elo(A, k=32.0, tie=0.005, orders=20, seed=0):
    rng = np.random.default_rng(seed)
    X, out = A.to_numpy(), np.zeros(A.shape[1])
    pairs = [(i, j) for i in range(X.shape[1]) for j in range(i + 1, X.shape[1])]
    for _ in range(orders):
        r = np.full(X.shape[1], 1000.0)
        for d in rng.permutation(len(X)):
            for i, j in pairs:
                diff = X[d, i] - X[d, j]
                s = 0.5 if abs(diff) < tie else float(diff > 0)
                e = 1 / (1 + 10 ** ((r[j] - r[i]) / 400))
                r[i] += k * (s - e)
                r[j] -= k * (s - e)
        out += r
    return pd.Series(out / orders, index=A.columns)


def perm_p(d, n=20000, seed=0):
    d = np.asarray(d, float)
    d = d[np.abs(d) > 0]
    if not len(d):
        return 1.0
    rng = np.random.default_rng(seed)
    T = d.sum()
    Tb = (rng.choice([-1.0, 1.0], size=(n, len(d))) * d).sum(1)
    return float((Tb >= T).mean())


def holm(p):
    p = pd.Series(p, dtype=float)
    o = p.sort_values()
    adj = (o * np.arange(len(o), 0, -1)).cummax().clip(upper=1.0)
    return adj.reindex(p.index)


def table(A, metric, pub=()):
    ref = REF if REF in A.columns else "reglean-encoder"          # a scope the reference does not cover yet: compare against the encoder
    M = multi(A)
    M["elo"] = elo(A)
    M["mean"] = A.mean()
    rows, pp, pw = {}, {}, {}
    for m in A.columns:
        if m == ref:
            continue
        d = (A[ref] - A[m]).to_numpy()
        rows[m] = ((d >= 0.0005).mean(), (d <= -0.0005).mean(), (np.abs(d) < 0.0005).mean())
        pp[m] = perm_p(d)
        nz = d[np.abs(d) > 0]
        pw[m] = wilcoxon(nz, alternative="greater").pvalue if len(nz) else 1.0
    pp, pw = holm(pp), holm(pw)
    M = M.sort_values("rank")
    col = {"rank": bold_best(M["rank"], False, 2), "elo": bold_best(M.elo, True, 0), "win": bold_best(M.win),
           "rauc": bold_best(M.rauc), "cd": bold_best(M.cd, False, 1), "mean": bold_best(M["mean"])}
    lines = [md_row(["Method", "Type", "Params", "Avg. rank ↓", "Elo ↑", "Winrate ↑", "rAUC ↑", "C∆ ↓", f"mean {metric.upper()} ↑",
                     f"{NAMES[ref].replace('ReGlean ', '')} W / L / T", "perm. p", "Wil. p"]), md_row(["---", "---"] + ["---:"] * 10)]
    for m in M.index:
        wlt = "–" if m == ref else "{:.2f} / {:.2f} / {:.2f}".format(*rows[m])
        p1 = "–" if m == ref else f"{pp[m]:.3f}"
        p2 = "–" if m == ref else f"{pw[m]:.3f}"
        lines.append(md_row([NAMES[m] + (" †" if m in pub else ""), KIND.get(m, "shallow"), f"{PARAMS.get(m, 0):,}" if m in PARAMS else "–",
                             f"{col['rank'][m]} ±{M.sd[m]:.2f}", col["elo"][m], col["win"][m], col["rauc"][m], col["cd"][m],
                             col["mean"][m], wlt, p1, p2]))
    return "\n".join(lines)


def main():
    global REF, COMP
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", nargs="*", default=[], help="more result folders (<bench>/<method>.csv), e.g. runs/bench")
    ap.add_argument("--write", action="store_true", help="write results/COMPREHENSIVE.md")
    ap.add_argument("--dens", action="store_true", help="DensBench instead (every method run here, nothing published)")
    ap.add_argument("--ref", default="reglean", help="method the W / L / T and p-value columns compare against (default reglean; the encoder where reglean has no result)")
    a = ap.parse_args()
    REF = a.ref
    if a.dens:
        return dens(load([RESULTS, *a.extra]), a.write)
    R = load([RESULTS, *a.extra])
    P = load([PUBLISHED]) if PUBLISHED.exists() else {}
    doc = ["# Comprehensive benchmark (OutFormer Table 4 format)", "",
           "Generated by `python -m bench.comprehensive --write`. Definitions: `bench/comprehensive.py`. "
           "W / L / T and p-values are ReGlean against each method "
           "(one-sided: the reference better; Holm-adjusted). "
           "Best **bold**, second <u>underlined</u>.", ""]
    for metric in ("auroc", "auprc"):
        for name, benches in SCOPES:
            A, missing, pub = matrix(R, benches, metric, P)
            doc += [f"## {name}: {metric.upper()}", "", f"{len(A)} datasets, {A.shape[1]} methods.", "", table(A, metric, pub), ""]
            if pub:
                doc += ["† published values, not run here (`results/published/README.md`): ADBench from the OutFormer paper "
                        "(Tables 34-35, 5 seeds), OddBench / OvRBench from the MacrOData paper's leaderboard (Ding et al., arXiv 2602.09329; same authors). "
                        "Unmarked baselines are run here (DeepSVDD on OddBench / OvRBench, nothing published there; 5 seeds).", ""]
            if missing:
                doc += ["Not ranked (no result on every dataset of this scope yet): " + ", ".join(NAMES[m] for m in missing) + ".", ""]
    text = "\n".join(doc)
    print(text)
    if a.write:
        (RESULTS / "COMPREHENSIVE.md").write_text(text)


def dens(R, write):
    """DensBench 352: the Table 4 columns, then mean AUROC per kind and per kind x P"""
    meta = pd.read_csv(DATA / "densbench" / "meta.csv").set_index("file")
    doc = ["# DensBench (density anomalies only)", "",
           "Generated by `python -m bench.comprehensive --extra runs/bench --dens --write`. Tables: `bench/densbench.py` "
           "(352 synthetic files, every anomalous cell inside its column's normal range). Every method run here. "
           "Not part of the 1,502 table. W / L / T and p-values: ReGlean against each method (one-sided, Holm-adjusted).", "",
           "Seeds (the split is fixed in each file, a seed only changes the model's own randomness): ReGlean encoder, OutFormer, FoMo-0D, kNN, LOF, "
           "IForest 5 seeds; DTE-NP, GOAD, DeepSVDD seed 0; TabPFN-OD 5 seeds on 174 files and seed 0 on 178. DTE-C, ICL, DDPM were stopped "
           "(185-694 s per file) and are not ranked.", ""]
    for metric in ("auroc", "auprc"):
        A, missing, _ = matrix(R, ("densbench",), metric)
        A.index = A.index.str.split(":").str[1]
        doc += [f"## {metric.upper()}", "", f"{len(A)} files, {A.shape[1]} methods.", "", table(A, metric), ""]
        if missing:
            doc += ["Not ranked (incomplete): " + ", ".join(NAMES[m] for m in missing) + ".", ""]
        if metric == "auroc":
            K = A.join(meta[["kind", "P"]])
            order = A.mean().sort_values(ascending=False).index
            by = K.groupby("kind")[list(order)].mean().T
            by["all"] = A.mean()[order]
            doc += ["### Mean AUROC per kind", "", by.round(3).rename(index=NAMES).to_markdown(), "",
                    "### Mean AUROC per kind and P (reference method / best other method)", ""]
            g = K.groupby(["kind", "P"])
            best = g[[m for m in order if m != REF]].mean()
            t = pd.DataFrame({NAMES[REF]: g[REF].mean(), "best other": best.max(1), "which": best.idxmax(1).map(NAMES)}).round(3)
            doc += [t.to_markdown(), ""]
    text = "\n".join(doc)
    print(text)
    if write:
        (RESULTS / "DENSBENCH.md").write_text(text)


if __name__ == "__main__":
    main()
