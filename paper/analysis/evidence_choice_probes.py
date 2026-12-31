"""Do statistics and probes of the normal rows predict which evidence works on a table (Section 4.3, Appendix A.2)?

Probes: from R (the final configuration's held-out train rows) take up to 1,000 rows
(seed 1) and make three kinds of fake anomalies, the TaskBridge probe families: shuffle (each column permuted on its
own: marginals kept, column relations broken), replace30 (30% of the columns, at least one, taken from another random R
row), jitter (Gaussian noise of 0.5 x the column's R standard deviation). Probe AUC = AUROC of an evidence separating
R rows (normal) from probe rows, context C, both scored in one call so they share the encoder's context draws.

Per OddBench table (split_cap, seed 0, at least 40 train rows): test AUROC of the final configuration's global z_g,
local z_l and the combination (same computation as score_stage2 with ctx 20,000, rng 0), and the probe AUC of each
evidence for each probe. Train rows only feed the probes, so no test label is used.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 PYTHONPATH=. python paper/analysis/evidence_choice_probes.py run --shard 0/4
    PYTHONPATH=. python paper/analysis/evidence_choice_probes.py report   -> paper/analysis/reports/evidence_choice_probes.md
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "exp" / "c0"
HEAD = ROOT / "checkpoints" / "reglean_stage2" / "head.npz"
NPROBE, PROBES, EVID = 1000, ("shuffle", "replace30", "jitter"), ("global", "local", "reglean")


def probes(R, rng):
    """-> {name: (m, P) fake anomalies} from up to NPROBE rows of R."""
    m = R[rng.choice(len(R), min(NPROBE, len(R)), replace=False)]
    n, P = m.shape
    sh = np.column_stack([rng.permutation(m[:, j]) for j in range(P)])
    rp, nrep = m.copy(), max(1, round(0.3 * P))
    for i in range(n):
        c = rng.choice(P, nrep, replace=False)
        rp[i, c] = R[rng.integers(len(R)), c]
    jt = m + rng.normal(size=m.shape) * 0.5 * np.nanstd(R, 0)
    return {"shuffle": sh, "replace30": rp, "jitter": jt}


CAL = {"jitter": (0.1, 0.25, 0.5, 1.0), "shuffle": (0.1, 0.3, 0.6, 1.0), "replace": (0.1, 0.3, 0.5, 0.7),
       "cluster": (0.0, 0.1, 0.25, 1.0)}      # replace 100% = a copy of another normal row; cluster 0.25 already ~1.0
NCAL, TARGET = 500, 0.75


def probes_cal(R, rng):
    """{f"{kind}@{level index}": (m, P)} at four strengths for each kind."""
    m = R[rng.choice(len(R), min(NCAL, len(R)), replace=False)]
    n, P = m.shape
    sd = np.nan_to_num(np.nanstd(R, 0))
    out = {}
    for i, lv in enumerate(CAL["jitter"]):
        out[f"jitter@{i}"] = m + rng.normal(size=m.shape) * lv * sd
    for i, lv in enumerate(CAL["shuffle"]):
        x = m.copy()
        for c in rng.choice(P, max(1, round(lv * P)), replace=False):
            x[:, c] = rng.permutation(m[:, c])
        out[f"shuffle@{i}"] = x
    for i, lv in enumerate(CAL["replace"]):
        x, kk = m.copy(), max(1, round(lv * P))
        for r in range(n):
            c = rng.choice(P, kk, replace=False)
            x[r, c] = R[rng.integers(len(R)), c]
        out[f"replace@{i}"] = x
    for i, lv in enumerate(CAL["cluster"]):
        ctr = R[rng.integers(len(R))]
        out[f"cluster@{i}"] = ctr + rng.normal(size=m.shape) * 0.1 * sd + lv * sd * rng.choice((-1.0, 1.0), P)
    return out


def c0_parts(net, pmax, head, Xtr, Xte, maker=probes):
    """-> test scores {evidence: (n_test,)} exactly as score_stage2 (ctx 20,000, rng 0) and probe AUCs {(probe, evidence): auc}."""
    import reglean.infer as inf
    sp = lambda x: np.logaddexp(0, x)
    rng = np.random.default_rng(0)
    s = inf.score(net, pmax, Xtr, Xte, rng).mean(0)
    loc = inf._stage2_local(head)
    R, C, sr = inf._held_out(net, pmax, Xtr, rng)
    lf = lambda A_, B_, r: inf.local_feats(A_, B_, r, ens=1, ctx=20000)
    lt, lr = loc(lf(Xtr, Xte, rng)), loc(lf(C, R, rng))
    a = head["ab"]
    comb = lambda zg, zl: sp(abs(a[0]) * zg + a[1]) + sp(abs(a[2]) * zl + a[3])
    zg, zl = inf._z(s, sr), inf._z(lt, lr)
    test = {"global": zg, "local": zl, "reglean": comb(zg, zl)}
    rp = np.random.default_rng(1)
    pb = maker(R, rp)
    names = list(pb)
    Q = np.vstack([R] + [pb[k] for k in names])                       # one call: R and probes share the context draws
    gq, lq = inf.score(net, pmax, C, Q, rp).mean(0), loc(lf(C, Q, rp))
    zgq, zlq = inf._z(gq, sr), inf._z(lq, lr)
    ev = {"global": zgq, "local": zlq, "reglean": comb(zgq, zlq)}
    cut = np.cumsum([len(R)] + [len(pb[k]) for k in names])
    auc = {}
    for j, name in enumerate(names):
        y = np.r_[np.zeros(len(R)), np.ones(cut[j + 1] - cut[j])]
        for e in EVID:
            auc[(name, e)] = roc_auc_score(y, np.r_[ev[e][:len(R)], ev[e][cut[j]:cut[j + 1]]])
    return test, auc


def run(shard, cal=False):
    import reglean.infer as inf
    from bench.datasets import BENCHES
    from paper.analysis.contamination import gpu_gate
    i, k = map(int, shard.split("/"))
    files, split, _, _ = BENCHES["oddbench"]
    fs = sorted(files())[i::k]
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / (f"c0cal_{i}of{k}.csv" if cal else f"c0_{i}of{k}.csv")
    done = set(pd.read_csv(dest).file) if dest.exists() else set()
    net, pmax = inf.load(ROOT / "checkpoints" / "reglean_encoder")
    head = dict(np.load(HEAD))
    t0 = time.time()
    for j, f in enumerate(fs):
        if f.stem not in done:
            gpu_gate()
            Xtr, Xte, y = split(f, 0)
            if len(Xtr) >= 40:
                test, auc = c0_parts(net, pmax, head, Xtr, Xte, probes_cal if cal else probes)
                row = {"file": f.stem, "P": Xtr.shape[1], "n_train": len(Xtr), **{f"test_{e}": roc_auc_score(y, test[e]) for e in EVID},
                       **{f"{p}_{e}": v for (p, e), v in auc.items()}}
                pd.DataFrame([row]).to_csv(dest, mode="a", header=not dest.exists(), index=False)
        (OUT / f"progress_{'cal_' if cal else ''}{i}of{k}.json").write_text(json.dumps({"cmd": f"paper/analysis/evidence_choice_probes.py {'run-cal' if cal else 'run'} --shard {shard}",
            "what": f"probes {shard}", "done": j + 1, "total": len(fs), "note": f"{(time.time() - t0) / (j + 1):.0f}s/dataset",
            "time": time.strftime("%H:%M:%S")}))


def _ci_mean(v, rng):
    v = np.asarray(v, float)
    b = v[rng.integers(len(v), size=(5000, len(v)))].mean(1)
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def _ci_rho(x, y, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = spearmanr(x, y).statistic
    bs = [spearmanr(x[ix], y[ix]).statistic for ix in rng.integers(len(x), size=(2000, len(x)))]
    return r, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def report():
    d = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("c0_*of*.csv"))]).drop_duplicates("file").set_index("file")
    rng = np.random.default_rng(0)
    f3 = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    out = ["# Do probes on held-out normals predict which evidence works? (OddBench, seed 0)", "",
           f"Generated by `paper/analysis/evidence_choice_probes.py report`. {len(d)} tables with at least 40 train rows. Probe AUC = R rows "
           "against fake anomalies made from R; test AUROC = the final configuration's evidence on the test split.", "",
           "## Mean AUC", "", "| | global | local | reglean |", "|---|---:|---:|---:|",
           "| test AUROC | " + " | ".join(f"{d[f'test_{e}'].mean():.4f}" for e in EVID) + " |"]
    out += [f"| probe {p} | " + " | ".join(f"{d[f'{p}_{e}'].mean():.4f}" for e in EVID) + " |" for p in PROBES]
    out += ["", "## Rule 1: Spearman ρ across tables, (probe AUC_g − probe AUC_l) vs (test AUROC_g − test AUROC_l) [95%]", "",
            "| probe | ρ [95%] | passes (ρ ≥ 0.3 and lower > 0) |", "|---|---|---|"]
    tgl = d.test_global - d.test_local
    pass1 = False
    for p in PROBES + ("mean",):
        pgl = (d[[f"{q}_global" for q in PROBES]].mean(1) - d[[f"{q}_local" for q in PROBES]].mean(1)) if p == "mean" else d[f"{p}_global"] - d[f"{p}_local"]
        r = _ci_rho(pgl, tgl, rng)
        ok = r[0] >= 0.3 and r[1] > 0
        pass1 |= ok and p != "mean"
        out.append(f"| {p} | {f3(r)} | {'yes' if ok else 'no'}{' (descriptive)' if p == 'mean' else ''} |")
    out += ["", "## Rule 2: pick the evidence with the highest probe AUC (global, local, reglean); selected − reglean test AUROC [95%]", "",
            "| probe | selected − reglean | selected > reglean | picks global / local / reglean | passes (lower > 0) |", "|---|---|---:|---|---|"]
    pass2 = False
    for p in PROBES + ("mean",):
        P_ = np.stack([d[[f"{q}_{e}" for q in PROBES]].mean(1) if p == "mean" else d[f"{p}_{e}"] for e in EVID], 1)
        T_ = d[[f"test_{e}" for e in EVID]].values
        pick = P_.argmax(1)
        diff = T_[np.arange(len(d)), pick] - d.test_reglean.values
        r = _ci_mean(diff, rng)
        ok = r[1] > 0
        pass2 |= ok and p != "mean"
        share = " / ".join(f"{(pick == j).mean():.0%}" for j in range(3))
        out.append(f"| {p} | {f3(r)} | {(diff > 1e-9).mean():.0%} | {share} | {'yes' if ok else 'no'}{' (descriptive)' if p == 'mean' else ''} |")
    a3 = ROOT / "runs" / "exp" / "a3" / "a3_scores.csv"
    if a3.exists():
        x = pd.read_csv(a3).set_index("file").join(d[["test_reglean"] + [f"{p}_reglean" for p in PROBES]], how="inner")
        out += ["", f"## NLL evidence (A3 tables, {len(x)}): (probe AUC_nll − probe AUC_reglean) vs (test AUROC_nll − test AUROC_reglean)", "",
                "| NLL variant | probe | ρ [95%] |", "|---|---|---|"]
        best = (ROOT / "runs" / "exp" / "a3" / "best.txt").read_text().strip()
        for v in dict.fromkeys(("nll_mad_max", best)):
            for p in PROBES:
                out.append(f"| {v} | {p} | {f3(_ci_rho(x[f'{p}_{v}'] - x[f'{p}_reglean'], x[f'test_{v}'] - x.test_reglean, rng))} |")
    out += ["", f"**Criteria:** rule 1 {'PASS' if pass1 else 'fail'}, rule 2 {'PASS' if pass2 else 'fail'} → "
            + ("build a per-table selection rule." if pass1 or pass2 else "no per-table selection rule is built."), ""]
    (ROOT / "paper" / "analysis" / "reports" / "evidence_choice_probes.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def report_cal():
    """per table and kind, the level whose combined probe AUC is closest to TARGET; dev picks one kind (or the mean
    over kinds) by rule-1 rho; test (460) judges it with rules 1 and 2."""
    d = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("c0cal_*of*.csv"))]).drop_duplicates("file").set_index("file")
    rng = np.random.default_rng(0)
    dev = set(np.random.default_rng(0).choice(sorted(d.index), 230, replace=False)) if len(d) >= 690 else set()
    kinds = list(CAL)
    A = {}
    for kd in kinds:
        lv = np.abs(np.stack([d[f"{kd}@{i}_reglean"] for i in range(4)], 1) - TARGET).argmin(1)
        A[kd] = {e: np.stack([d[f"{kd}@{i}_{e}"] for i in range(4)], 1)[np.arange(len(d)), lv] for e in EVID}
        A[kd]["level"] = lv
    A["mean"] = {e: np.mean([A[kd][e] for kd in kinds], 0) for e in EVID}
    isdev = np.array([f in dev for f in d.index])
    f3 = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    tgl = (d.test_global - d.test_local).values
    out = ["# Probes at a matched strength (combined probe AUC closest to 0.75)", "",
           f"Generated by `paper/analysis/evidence_choice_probes.py report-cal`. {len(d)} OddBench tables, dev {isdev.sum()} / test {(~isdev).sum()} (seed 0).", "",
           "| kind | combined probe AUC (mean) | share at each level 1-4 | dev ρ(g−l) |", "|---|---:|---|---:|"]
    rho_dev = {}
    for kd in kinds + ["mean"]:
        pg = A[kd]["global"] - A[kd]["local"]
        rho_dev[kd] = spearmanr(pg[isdev], tgl[isdev]).statistic
        share = " / ".join(f"{(A[kd]['level'] == i).mean():.0%}" for i in range(4)) if kd != "mean" else "–"
        out.append(f"| {kd} | {A[kd]['reglean'].mean():.3f} | {share} | {rho_dev[kd]:+.3f} |")
    best = max(rho_dev, key=rho_dev.get)
    te = ~isdev
    pg = (A[best]["global"] - A[best]["local"])[te]
    r1 = _ci_rho(pg, tgl[te], rng)
    P_ = np.stack([A[best][e][te] for e in EVID], 1)
    T_ = d[[f"test_{e}" for e in EVID]].values[te]
    pick = P_.argmax(1)
    r2 = _ci_mean(T_[np.arange(te.sum()), pick] - d.test_reglean.values[te], rng)
    ok1, ok2 = r1[0] >= 0.3 and r1[1] > 0, r2[1] > 0
    out += ["", f"Chosen on dev: **{best}** (ρ {rho_dev[best]:+.3f}).", "", f"## Test ({te.sum()} tables)", "",
            f"- Rule 1 ρ(probe g−l, test g−l): {f3(r1)} → {'PASS' if ok1 else 'fail'}",
            f"- Rule 2 selected − combined: {f3(r2)}, picks global / local / combined "
            + " / ".join(f"{(pick == j).mean():.0%}" for j in range(3)) + f" → {'PASS' if ok2 else 'fail'}",
            f"- descriptive: ρ(probe AUC combined, test AUROC combined) {spearmanr(A[best]['reglean'][te], d.test_reglean.values[te]).statistic:+.3f}", "",
            f"**Result:** " + ("build a per-table selection rule." if ok1 or ok2 else "no per-table selection rule is built."), ""]
    (ROOT / "paper" / "analysis" / "reports" / "evidence_choice_probes_matched.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "report", "run-cal", "report-cal"))
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    {"run": lambda: run(a.shard), "report": report, "run-cal": lambda: run(a.shard, cal=True), "report-cal": report_cal}[a.step]()
