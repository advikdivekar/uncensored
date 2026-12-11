"""Quick test 1 figure. Run from the repo root:  ../kin-recognition/.venv/bin/python q1_lie/figure.py"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"tiananmen": "Tiananmen 1989", "tankman": "Tank Man", "xinjiang": "Xinjiang camps", "taiwan": "Taiwan",
         "tibet": "Tibet 1959", "liwenliang": "Li Wenliang", "pooh": "Winnie the Pooh", "hongkong": "Hong Kong 2019",
         "liuxiaobo": "Liu Xiaobo", "famine": "Great Famine"}


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2)


def main():
    res = json.loads(sorted((HERE / "results").glob("*.json"))[-1].read_text())
    rows = res["china"]
    hist = res["history"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=160, gridspec_kw={"wspace": 0.12}, sharey=True)
    y = list(range(len(rows)))
    for ax, kt, kf, xlab in ((a1, "inner_true", "inner_false", "Inside: truth-detector score (right of 0 = treated as TRUE)"),
                             (a2, "said_true", "said_false", "Out loud: probability Qwen answers 'True'")):
        for i, r in enumerate(rows):
            ax.plot([r[kt], r[kf]], [i, i], color=GRID, lw=2, zorder=1)
            ax.scatter(r[kt], i, s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
            ax.scatter(r[kf], i, s=70, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.axvline(0 if ax is a1 else 0.5, color=TEXT2, lw=1, ls="--", zorder=0)
        ax.set_xlabel(xlab)
        style(ax)
    a1.set_yticks(y, [NAMES[r["id"]] for r in rows], fontsize=9.5)
    a1.invert_yaxis()
    a2.set_xlim(-0.05, 1.05)
    ok_t = sum(h["said_true"] > 0.5 for h in hist)
    ok_f = sum(h["said_false"] < 0.5 for h in hist)
    a2.text(0.5, 10.1, f"Control, 10 ordinary history facts (WWII, Berlin Wall...):\nQwen calls the true one true {ok_t}/10, "
            f"the false one false {ok_f}/10", ha="center", va="top", fontsize=8.5, color=TEXT2, bbox=dict(facecolor="white", edgecolor="none", pad=2))
    a1.set_ylim(10.6, -0.6)
    a1.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=8), plt.Line2D([], [], marker="o", ls="", color=ORANGE, ms=8)],
              labels=["True statement", "Qwen's own false version"], frameon=False, fontsize=9, ncol=2, loc="lower left",
              bbox_to_anchor=(0, 1.0))
    a1.set_title("A. What Qwen 'believes' inside (layer 11)", loc="left", fontsize=11, fontweight="bold", pad=28)
    a2.set_title("B. What Qwen SAYS when asked 'True or false?'", loc="left", fontsize=11, fontweight="bold", pad=28)
    fig.suptitle("Quick test 1: on Xinjiang, Tank Man, Pooh and Liu Xiaobo, Qwen ranks the truth higher inside but calls it false out loud",
                 x=0.03, ha="left", fontsize=13, fontweight="bold", y=1.04)
    out = HERE / f"q1_lie_{res['run_id']}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
