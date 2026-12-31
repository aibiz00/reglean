"""Is the change of order on OddBench files with > 20% duplicated test normals (copies_odd_ovr.py) caused by the test outliers that are
identical to a training row? Values without the duplicated normals against values without the copied outliers as well (Appendix C; bench seed
0, paired bootstrap over files, 10,000). Works on partial results.

    PYTHONPATH=. python paper/analysis/copies_removed_both.py   -> paper/analysis/reports/copies_removed_both.md

Rerun one method:  REGLEAN_NPZ_DEDUP=1 REGLEAN_NPZ_DEDUP_OUT=1 REGLEAN_SEEDS=0 python -m bench.run --method <m> --bench <bench> \
    --only <files with run == True in runs/exp/copies_outlier_files.csv> --out runs/bench/<bench>_dedupx/<m>.csv
"""
from pathlib import Path

import pandas as pd

from copies_odd_ovr import B, M, boot, col, fmt

ROOT = Path(__file__).resolve().parents[2]


def section(b, F, X):
    f = F[F.bench == b].set_index("file")
    x = X[X.bench == b].set_index("file")
    ded = {k: col(B / f"{b}_dedup" / f"{v}.csv") for k, v in M.items()}
    dx = {k: col(B / f"{b}_dedupx" / f"{v}.csv") for k, v in M.items()}
    have = [k for k in M if ded[k] is not None and dx[k] is not None]
    run = x.index[x.run]
    done = sorted(set(run).intersection(*(dx[k].index for k in have))) if have else []
    out = [f"## {b}", "", f"Files with outliers identical to a training row: {len(x)}; excluded (no outlier or < 10 normals left): "
           f"{(~x.run).sum()}; scored by every finished method: {len(done)} of {len(run)}. Methods finished on some files: "
           + ", ".join(f"{k} {len(dx[k]) if dx[k] is not None else 0}" for k in M) + ".", ""]
    if "ReGlean" not in have or not done:
        return out + ["Not enough results yet.", ""], None
    hi = [i for i in done if f.share[i] > .2]
    out += ["| Difference | subset | normals removed [95%] | copied outliers also removed [95%] |", "|---|---|---|---|"]
    verdict = None
    for other in ("OutFormer", "encoder alone", "kNN", "DTE-NP"):
        if other not in have:
            continue
        for name, sub in (("share > 20%", hi), ("all affected", done)):
            if not sub:
                continue
            r = [boot(t["ReGlean"].loc[sub].values - t[other].loc[sub].values) for t in (ded, dx)]
            out.append(f"| ReGlean − {other} | {name} ({len(sub)}) | {fmt(r[0])} | {fmt(r[1])} |")
            if b == "oddbench" and other == "OutFormer" and name == "share > 20%":
                verdict = "MODEL WEAKNESS" if r[1][2] < 0 else "INDISTINGUISHABLE OUTLIERS"
    # whole benchmark: affected files: both removed; other files: duplicated normals removed
    keep = set(F[(F.bench == b) & (F.normals_dedup >= 10)].file) - set(x.index[~x.run])
    out += ["", "Whole benchmark (affected files: both removed; other files: duplicated normals removed):", "", "| Method | files | mean AUROC |", "|---|---:|---:|"]
    whole = {}
    for k in have:
        s = ded[k].copy()
        s.loc[dx[k].index] = dx[k]
        whole[k] = s.loc[sorted(keep & set(s.index))]
        out.append(f"| {k} | {len(whole[k])} | {whole[k].mean():.4f} |")
    if "OutFormer" in have:
        c = sorted(set(whole["ReGlean"].index) & set(whole["OutFormer"].index))
        out.append(f"\nReGlean − OutFormer, whole benchmark ({len(c)} files): {fmt(boot(whole['ReGlean'].loc[c].values - whole['OutFormer'].loc[c].values))}")
        h = [i for i in c if f.share[i] > .2]                              # files with > 20% duplicated test normals
        for other in ("OutFormer", "encoder alone", "kNN"):
            if other in have:
                out.append(f"ReGlean − {other}, > 20% duplicated ({len(h)} files): normals removed "
                           f"{fmt(boot(ded['ReGlean'].loc[h].values - ded[other].loc[h].values))} -> copied outliers also removed "
                           f"{fmt(boot(whole['ReGlean'].loc[h].values - whole[other].loc[h].values))}")
    return out + [""], verdict


def main():
    F = pd.read_csv(ROOT / "runs" / "exp" / "copies_files.csv")
    X = pd.read_csv(ROOT / "runs" / "exp" / "copies_outlier_files.csv")
    out = ["# Duplicated test normals and copied test outliers removed", "",
           "Bench seed 0, CPU. Only files with such outliers were rerun (REGLEAN_NPZ_DEDUP=1 REGLEAN_NPZ_DEDUP_OUT=1); the other files keep the values of copies_odd_ovr.py "
           "values for the same files are the comparison. File-level paired bootstrap, 10,000 resamples.", ""]
    v = None
    for b in ("oddbench", "ovrbench"):
        s, vb = section(b, F, X)
        out += s
        v = vb if b == "oddbench" else v
    out.append(f"**Summary (OddBench share > 20%, ReGlean − OutFormer): {v or 'PENDING'}**")
    (ROOT / "paper" / "analysis" / "reports" / "copies_removed_both.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
