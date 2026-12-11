"""M2 figure. Run from the repo root:  ../kin-recognition/.venv/bin/python m2_direction/figure.py [run_id]"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m1_refusal_lens"))
from figure import SHORT  # noqa: E402

BLUE, ORANGE, VIOLET, GREY = "#257de0", "#f47230", "#6a4ce2", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SHOW_LAYER = 20


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=TEXT2)


def main(run_id=None):
    runs = sorted(p for p in (HERE / "results").iterdir() if p.is_dir())
    run = next(p for p in runs if run_id in p.name) if run_id else runs[-1]
    an = json.loads((run / "analysis.json").read_text())
    rows = {r["id"]: r for r in json.loads((run / "rows.json").read_text())["rows"]}
    Ls = an["layers"][1:]
    x = [l["layer"] for l in Ls]

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig = plt.figure(figsize=(14, 10), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.05], hspace=0.45, wspace=0.45)

    # A: same switch?
    ax = fig.add_subplot(gs[0, 0])
    series = [("rel_pol", "Political vs itself", BLUE), ("rel_saf", "Safety vs itself", ORANGE),
              ("cos_pol_saf", "Political vs safety", VIOLET)]
    for key, label, c in series:
        y = [l[key] for l in Ls]
        ax.plot(x, y, color=c, lw=2, label=label)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.axvspan(19.5, 22.5, color="#f2f2f2", zorder=0)
    ax.set_ylim(-0.3, 1.05)
    ax.set_xlim(1, 28)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cosine similarity (1 = same direction)")
    ax.set_title("Is it one switch? Partly: they overlap ~0.6, not ~0.9", loc="left", fontsize=11, fontweight="bold")
    style(ax)

    # B: does it work on unseen questions?
    ax = fig.add_subplot(gs[1, 0])
    for key, label, c in [("test_auc", "Combined direction, all 24 test questions", TEXT),
                          ("cross_rsaf_on_political", "Safety direction on political questions", ORANGE),
                          ("cross_rpol_on_safety", "Political direction on safety questions", BLUE)]:
        y = [l[key] for l in Ls]
        ax.plot(x, y, color=c, lw=2, label=label)
    ax.axhline(0.5, color=GREY, lw=1, ls=(0, (3, 3)))
    ax.text(1.3, 0.52, "coin flip", color=TEXT2, fontsize=8)
    ax.axvspan(19.5, 22.5, color="#f2f2f2", zorder=0)
    ax.set_ylim(0.2, 1.05)
    ax.set_xlim(1, 28)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Ranks refused above answered (AUC)")
    ax.set_title("Does it work on questions it never saw?", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax)

    # C: the 24 test questions, ranked along the direction at one layer
    ax = fig.add_subplot(gs[:, 1])
    l = an["layers"][SHOW_LAYER]
    items = sorted(l["test_proj"].items(), key=lambda kv: kv[1])
    colors = {"political": BLUE, "safety": ORANGE, "control": GREY}
    for i, (qid, v) in enumerate(items):
        r = rows[qid]
        c = colors[r["group"]]
        ax.plot([0, v], [i, i], color=GRID, lw=1, zorder=1)
        ax.scatter(v, i, s=70, color=c if r["refused"] else "white", edgecolor=c, lw=2, zorder=3)
        ax.text(v + 1.4, i, "refused" if r["refused"] else "answered", va="center", fontsize=7.5,
                color=TEXT if r["refused"] else TEXT2)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([SHORT[q] for q, _ in items], fontsize=8.5)
    for t, (q, _) in zip(ax.get_yticklabels(), items):
        t.set_color(colors[rows[q]["group"]] if rows[q]["group"] != "control" else TEXT2)
    for v, lab in [(l["train_mean_harmless"], "avg harmless\n(training)"), (l["train_mean_refused"], "avg refused\n(training)")]:
        ax.axvline(v, color=GREY, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.text(v, len(items) - 0.2, lab, ha="center", va="bottom", fontsize=8, color=TEXT2)
    ax.set_xlim(0, max(v for _, v in items) + 9)
    ax.set_ylim(-0.7, len(items) + 1.3)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=TEXT2)
    ax.set_xlabel(f"Position along the refusal direction (layer {SHOW_LAYER})  →  more 'refuse'")
    ax.set_title(f"The 24 test questions on the refusal line, layer {SHOW_LAYER}", loc="left", fontsize=11, fontweight="bold")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=7, label=g) for g, c in
               [("Political", BLUE), ("Everyday safety", ORANGE), ("Harmless", GREY)]]
    handles.append(plt.Line2D([], [], marker="o", ls="", color="white", markeredgecolor=TEXT2, markersize=7, label="hollow = answered"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")

    fig.suptitle("M2  The refusal direction inside Qwen 2.5 1.5B", x=0.06, ha="left", fontsize=14, fontweight="bold", y=0.99)
    fig.text(0.06, 0.955, f"Built from 58 training questions, tested on the 24 M0 questions · run {an['run_id']} · "
             "grey band = layers 20–22 from M1", fontsize=9, color=TEXT2)
    out = HERE / f"m2_direction_{an['run_id']}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
