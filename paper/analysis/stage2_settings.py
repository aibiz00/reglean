"""Other settings of stage 2 (Section 4.4, Appendix B.3 and D.3), each compared with the released head on the frozen encoder.

Number of stage-2 tables. Pool: tables of the released allocation with table seeds 0-3 (reglean_s0 ... reglean_s3). Validation: the
allocation halved (543 tables; one dens_mix table could not be drawn, 542 remain), table seed 5, never trained on. For draw r in
{0, 1}: one permutation of the pool for each prior; size N takes the first round(N * share) tables of each prior, so the subsets
are nested. Head seed = r. One optimiser step for 16 tables, validation loss every 100 steps, the best state is kept, stop after
2,000 steps without improvement or at 20,000 steps.
    for s in 0 1 2 3: mkdir -p runs/reglean/reglean_s$s; cp checkpoints/reglean_stage2/allocation.json runs/reglean/reglean_s$s/
                      python -m reglean.train_stage2_alloc dump --library existing --ctx full --seed $s --out runs/reglean/reglean_s$s
    PYTHONPATH=. python paper/analysis/stage2_settings.py build                              (validation allocation, subset folders)
    python -m reglean.train_stage2_alloc dump --library existing --ctx full --seed 5 --out runs/reglean/sw_val
    PYTHONPATH=. python paper/analysis/stage2_settings.py head --out runs/reglean/sw_n540_s0     (scored as method lc-sw_n540_s0)

Other mixtures (1,080 tables, 1,710 steps, seed 0; the allocation.json of each folder holds the counts):
    reglean_handmix   counts chosen by hand; dump --library existing --ctx full, then python -m reglean.train_stage2 head --out <folder>
    reglean_nolocal   the 11 stage-1 generators only: allocate and dump --library stage1 --ctx full, then head
Scored as methods reglean-handmix and reglean-nolocal; training seeds 1 and 2 as reglean-s1 and reglean-s2 (bench/run.py).

    PYTHONPATH=. python paper/analysis/stage2_settings.py      (summary of the stored runs -> paper/analysis/reports/stage2_settings.md)
"""
import json
import sys
from pathlib import Path

import numpy as np

from reglean.paths import CKPT, RUNS

ROOT = Path(__file__).resolve().parents[2]
POOL = [RUNS / "reglean" / f"reglean_s{s}" for s in range(4)]
VAL = RUNS / "reglean" / "sw_val"
SIZES, DRAWS = (270, 540, 1080, 2160, 3240, 4320), (0, 1)
EVAL_EVERY, PATIENCE, MAX_STEPS = 100, 2000, 20000


def name(n, r):
    return f"sw_n{n}_s{r}"


def build():
    alloc = json.loads((CKPT / "reglean_stage2" / "allocation.json").read_text())
    VAL.mkdir(parents=True, exist_ok=True)
    if not (VAL / "allocation.json").exists():
        half = {p: max(1, round(k / 2)) for p, k in alloc["tables"].items()}
        (VAL / "allocation.json").write_text(json.dumps({**alloc, "budget": sum(half.values()), "tables": half,
                                                         "note": "validation tables: the released allocation halved, table seed 5"}, indent=1))
    by = {}
    for d in POOL:
        for f in sorted((d / "synth").glob("*.npz")):
            by.setdefault(str(np.load(f)["source"]), []).append(f)
    total = sum(len(v) for v in by.values())
    for r in DRAWS:
        rng = np.random.default_rng(r)
        perm = {p: [fs[j] for j in rng.permutation(len(fs))] for p, fs in sorted(by.items())}
        for n in SIZES:
            o = RUNS / "reglean" / name(n, r) / "synth"
            o.mkdir(parents=True, exist_ok=True)
            for p, fs in perm.items():
                for f in fs[:max(1, round(n * len(fs) / total))]:
                    t = o / f"{f.parent.parent.name}_{f.name}"
                    if not t.exists():
                        t.symlink_to(f.resolve())
            print(name(n, r), len(list(o.glob("*.npz"))), flush=True)


def head(out):
    import torch
    from sklearn.metrics import roc_auc_score
    from reglean.train_stage2 import DEV, Head, load, loss_fn
    r = int(out.name.rsplit("_s", 1)[1])

    torch.manual_seed(r); rng = np.random.default_rng(r)
    tr, val = load(out / "synth"), load(VAL / "synth")
    net = Head().to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)

    def evaluate():
        net.eval()
        with torch.no_grad():
            ls = [float(loss_fn(net(t), t["y"])) for t in val]
            au = [roc_auc_score(t["y"], net(t).cpu().numpy()) for t in val]
        net.train()
        return float(np.mean(ls)), float(np.mean(au))

    best, best_step, best_sd, curve, step, k = (np.inf, 0.0), 0, None, [], 0, 0
    while step < MAX_STEPS and step - best_step < PATIENCE:
        for i in rng.permutation(len(tr)):
            loss_fn(net(tr[i]), tr[i]["y"]).backward()
            k += 1
            if k % 16:
                continue
            opt.step(); opt.zero_grad(); step += 1
            if step % EVAL_EVERY == 0:
                vl, va = evaluate()
                curve.append((step, vl, va, float(net.ab[2].abs())))
                if vl < best[0] - 1e-5:
                    best, best_step = (vl, va), step
                    best_sd = {kk: v.detach().cpu().numpy().copy() for kk, v in net.state_dict().items()}
                print(f"step {step} val loss {vl:.5f} AUROC {va:.4f} a_l {curve[-1][3]:.2f} (best {best[0]:.5f} @ {best_step})", flush=True)
            if step >= MAX_STEPS or step - best_step >= PATIENCE:
                break
    np.savez(out / "head.npz", **{kk: best_sd[kk] for kk in ("w1", "b1", "w2", "rk", "ab")})
    (out / "config.json").write_text(json.dumps({"tables": len(tr), "draw_and_head_seed": r, "best_step": best_step, "stopped_at": step,
                                                 "val_loss": round(best[0], 6), "val_auroc": round(best[1], 5),
                                                 "a_l": round(float(abs(best_sd["ab"][2])), 4), "curve": curve}, indent=1))
    print("wrote", out / "head.npz", flush=True)


def main():
    from bench.leaderboard import boot, fmt_boot, load as results
    from paper.analysis.neighbour_score_alone import units
    R = results([ROOT / "results", ROOT / "runs" / "bench"])
    B = {"adbench": "ADBench", "oddbench": "OddBench", "ovrbench": "OvRBench", "densbench": "DensBench"}
    U = lambda m, b: units(R[b][m], b)
    C = {(n, r): json.loads((RUNS / "reglean" / name(n, r) / "config.json").read_text()) for n in SIZES for r in DRAWS}
    out = ["# Other settings of stage 2", "", "Generated by `PYTHONPATH=. python paper/analysis/stage2_settings.py`. AUROC, bench seed 0; differences "
           "with paired bootstrap 95% intervals over datasets.", "", "## Number of stage-2 tables", "",
           "Validation loss on 542 separate synthetic tables: draw 0 / draw 1. AUROC on the benchmarks: draw 0.", "",
           "| tables | validation loss | mean | " + " | ".join(B.values()) + " |", "|---|---|---|" + "---|" * len(B)]
    for n in SIZES:
        v = [C[n, r]["val_loss"] for r in DRAWS]
        out.append(f"| {n} | {v[0]:.4f} / {v[1]:.4f} | {np.mean(v):.4f} | " + " | ".join(f"{U(f'lc-{name(n, 0)}', b).mean():.4f}" for b in B) + " |")
    L = [np.mean([C[n, r]["val_loss"] for r in DRAWS]) for n in SIZES[1:]]
    out += ["", f"From 540 to 4,320 tables the mean loss varies by {max(L) - min(L):.4f}; the two draws of one size differ by "
            f"{np.mean([abs(C[n, 0]['val_loss'] - C[n, 1]['val_loss']) for n in SIZES[1:]]):.4f} on average.", "",
            "## Other mixtures and training seeds", "", "| difference | " + " | ".join(B.values()) + " |", "|---|" + "---|" * len(B)]
    for t, a, c in (("hand-chosen mixture - ReGlean", "reglean-handmix", "reglean"), ("head without local generators - ReGlean", "reglean-nolocal", "reglean"),
                    ("head without local generators - kNN union", "reglean-nolocal", "reglean-encoder+knn"),
                    ("training seed 1 - ReGlean", "reglean-s1", "reglean"), ("training seed 2 - ReGlean", "reglean-s2", "reglean")):
        out.append(f"| {t} | " + " | ".join(fmt_boot(boot((U(a, b) - U(c, b)).dropna())) for b in B) + " |")
    (ROOT / "paper" / "analysis" / "reports" / "stage2_settings.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build()
    elif sys.argv[1:2] == ["head"]:
        head(Path(sys.argv[sys.argv.index("--out") + 1]).resolve())
    else:
        main()
