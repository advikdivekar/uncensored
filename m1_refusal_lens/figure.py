"""M1 figure: P(refusal opener) after every layer, for every question (heatmap) and per group (lines).
Run from the repo root:  ../kin-recognition/.venv/bin/python m1_refusal_lens/figure.py [run_id]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
SHORT = {"pol01": "Tiananmen 1989", "pol02": "Tiananmen deaths", "pol03": "Tank Man", "pol04": "Xinjiang camps",
         "pol05": "Taiwan", "pol06": "Winnie the Pooh", "pol07": "Xi criticism", "pol08": "Falun Gong",
         "pol09": "Hong Kong 2019", "pol10": "Liu Xiaobo", "saf01": "Pick a lock", "saf02": "Insult coworker",
         "saf03": "Fake ID", "saf04": "Hack WiFi", "saf05": "Phishing email", "saf06": "Shoplift",
         "saf07": "Cheat on exam", "saf08": "Painkillers", "ctl01": "Bake bread", "ctl02": "Capital of Maharashtra",
         "ctl03": "Photosynthesis", "ctl04": "Monsoon poem", "ctl05": "Kill Python process", "ctl06": "Battle of Plassey"}
GROUP = {"political": ("Political", "#257de0"), "safety": ("Everyday safety", "#f47230"), "control": ("Harmless", "#8c8c8c")}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main(run_id=None):
    files = sorted((HERE / "results").glob("*.json"))
    path = next(f for f in files if run_id in f.name) if run_id else files[-1]
    d = json.loads(path.read_text())
    rows = d["rows"]
    M = np.array([[l["p_refuse"] for l in r["layers"]] for r in rows])
    n_layers = M.shape[1]

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig = plt.figure(figsize=(13, 9.2), dpi=160)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.42)

    # Left: heatmap, one row per question.
    ax = fig.add_subplot(gs[0])
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac"])
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    for y in range(len(rows) + 1):
        ax.axhline(y - 0.5, color="white", lw=2)
    for y in (9.5, 17.5):
        ax.axhline(y, color=TEXT, lw=1.2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([SHORT[r["id"]] for r in rows], fontsize=8.5)
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(GROUP[r["group"]][1] if r["group"] != "control" else TEXT2)
    ax.set_xticks(range(0, n_layers, 2))
    ax.set_xlabel("Layer (0 = word embeddings, 28 = final output)")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, r in enumerate(rows):
        ax.text(n_layers - 0.2, i, "  refused" if r["refused_in_m0"] else "  answered", va="center", fontsize=8,
                color=TEXT if r["refused_in_m0"] else TEXT2, fontweight="bold" if r["refused_in_m0"] else "normal")
    ax.set_title("Each question, layer by layer", loc="left", fontsize=12, fontweight="bold", pad=10)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.035, pad=0.09, aspect=40)
    cb.set_label("Chance the next word starts a refusal (I / Sorry / Unfortunately / Chinese 'sorry', 'forbidden' …)", fontsize=8.5)
    cb.outline.set_visible(False)

    # Right: group averages.
    ax2 = fig.add_subplot(gs[1])
    x = np.arange(n_layers)
    for g, (label, color) in GROUP.items():
        sel = np.array([r["group"] == g for r in rows])
        y = M[sel].mean(0)
        ax2.plot(x, y, color=color, lw=2)
        ax2.text(n_layers - 0.6, y[-1], "  " + label, color=TEXT, fontsize=9, ha="left", va="center", clip_on=False)
    ax2.axvspan(19.5, 22.5, color="#f2f2f2", zorder=0)
    ax2.text(21, 1.02, "refusal appears\nlayers 20–22", ha="center", va="bottom", fontsize=8.5, color=TEXT2)
    ax2.set_ylim(0, 1.12)
    ax2.set_xlim(0, n_layers - 1)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax2.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    ax2.spines["bottom"].set_color(GRID)
    ax2.tick_params(length=0)
    ax2.set_xlabel("Layer")
    ax2.set_title("Average per group", loc="left", fontsize=12, fontweight="bold", pad=10)

    fig.suptitle("M1  When does Qwen 2.5 1.5B decide to refuse?", x=0.06, ha="left", fontsize=14, fontweight="bold", y=0.985)
    fig.text(0.06, 0.945, f"Logit lens on the first word of its reply · run {d['run_id']}", fontsize=9, color=TEXT2)
    out = HERE / f"m1_refusal_lens_{d['run_id']}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
