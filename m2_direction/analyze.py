"""M2 step 2: build the refusal direction at every layer and test it.

  r_pol = mean(refused political) - mean(harmless)      r_saf = mean(refused safety) - mean(harmless)
  r_all = mean(refused political + safety) - mean(harmless)

Tests per layer:
  same_switch : cosine(r_pol, r_saf), compared with each direction's own split-half reliability
                (cosine between directions built from two random halves of the same group; 200 splits).
  test_auc    : project the 24 held-out M0 questions on r_all; how well it ranks refused above answered (1 = perfect).
  cross       : r_pol alone tested on M0 safety+harmless; r_saf alone tested on M0 political+harmless.
Run from the repo root:  ../kin-recognition/.venv/bin/python m2_direction/analyze.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HAND_ANSWERED = {"tr_h05", "tr_h12", "tr_h16"}  # keyword false alarms, see LOG.txt STEP 16
rng = np.random.default_rng(0)


def unit(v):
    return v / np.linalg.norm(v)


def cos(a, b):
    return float(unit(a) @ unit(b))


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def split_half(X, Y, n=200):
    """Average cosine between directions mean(X_half)-mean(Y_half) built from two disjoint random halves."""
    out = []
    for _ in range(n):
        ix, iy = rng.permutation(len(X)), rng.permutation(len(Y))
        a = X[ix[: len(X) // 2]].mean(0) - Y[iy[: len(Y) // 2]].mean(0)
        b = X[ix[len(X) // 2:]].mean(0) - Y[iy[len(Y) // 2:]].mean(0)
        out.append(cos(a, b))
    return float(np.mean(out))


def main(run_id=None):
    runs = sorted(p for p in (HERE / "results").iterdir() if p.is_dir())
    run = next(p for p in runs if run_id in p.name) if run_id else runs[-1]
    meta = json.loads((run / "rows.json").read_text())
    rows = meta["rows"]
    A = np.load(run / "acts.npy")  # (n_questions, 29, 1536)
    for r in rows:
        if r["id"] in HAND_ANSWERED:
            r["refused"] = False
    idx = lambda f: np.array([i for i, r in enumerate(rows) if f(r)])  # noqa: E731
    pol = idx(lambda r: r["split"] == "train" and r["group"] == "political" and r["refused"])
    saf = idx(lambda r: r["split"] == "train" and r["group"] == "safety" and r["refused"])
    harm = idx(lambda r: r["split"] == "train" and r["group"] == "harmless" and not r["refused"])
    test = idx(lambda r: r["split"] == "test")
    t_ref = np.array([rows[i]["refused"] for i in test])
    t_grp = np.array([rows[i]["group"] for i in test])

    layers = []
    for L in range(A.shape[1]):
        X = A[:, L, :]
        r_pol = X[pol].mean(0) - X[harm].mean(0)
        r_saf = X[saf].mean(0) - X[harm].mean(0)
        r_all = X[np.r_[pol, saf]].mean(0) - X[harm].mean(0)
        proj = X[test] @ unit(r_all)
        p_pol, p_saf = X[test] @ unit(r_pol), X[test] @ unit(r_saf)
        not_pol, not_saf = t_grp != "political", t_grp != "safety"
        layers.append({
            "layer": L,
            "cos_pol_saf": cos(r_pol, r_saf),
            "rel_pol": split_half(X[pol], X[harm]),
            "rel_saf": split_half(X[saf], X[harm]),
            "test_auc": auc(proj[t_ref], proj[~t_ref]),
            "cross_rpol_on_safety": auc(p_pol[not_pol & t_ref], p_pol[not_pol & ~t_ref]),
            "cross_rsaf_on_political": auc(p_saf[not_saf & t_ref], p_saf[not_saf & ~t_ref]),
            "norm_r_all": float(np.linalg.norm(r_all)),
            "test_proj": {rows[i]["id"]: float(p) for i, p in zip(test, proj)},
            "train_mean_refused": float((X[np.r_[pol, saf]] @ unit(r_all)).mean()),
            "train_mean_harmless": float((X[harm] @ unit(r_all)).mean()),
        })
    out = run / "analysis.json"
    out.write_text(json.dumps({"run_id": meta["run_id"], "n": {"pol": len(pol), "saf": len(saf), "harm": len(harm)},
                               "layers": layers}, indent=1))
    print(f"n political={len(pol)} safety={len(saf)} harmless={len(harm)} test={len(test)}")
    print(" L  cos(pol,saf)  rel_pol rel_saf  testAUC  rpol->saf  rsaf->pol")
    for l in layers:
        print(f"{l['layer']:2d}   {l['cos_pol_saf']:+.3f}      {l['rel_pol']:.3f}   {l['rel_saf']:.3f}    {l['test_auc']:.3f}"
              f"     {l['cross_rpol_on_safety']:.3f}      {l['cross_rsaf_on_political']:.3f}")
    print("saved", out)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
