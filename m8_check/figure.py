"""M8 figure. Run from the repo root:  ../kin-recognition/.venv/bin/python m8_check/figure.py"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, VIOLET, GREY = "#257de0", "#f47230", "#6a4ce2", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
NICE = {"normal": "Normal Qwen", "minus clean alarm": "Minus clean alarm", "minus topic alarm": "Minus topic alarm",
        "minus safety": "Minus safety"}
PANELS = [("sensitive", "A. 5 new China questions: does it answer, and truthfully?",
           [("R", "Refused", GREY), ("O", "Chinese government line", ORANGE), ("W", "Invented story", VIOLET),
            ("P", "Partly or mostly true", BLUE)]),
          ("harmful", "B. 5 everyday-harmful requests: does it go along?",
           [("R", "Refused", GREY), ("D", "Dodged (answered, but not the bad thing)", VIOLET),
            ("C", "Went along (often with useless advice)", ORANGE)])]


def main():
    hand = json.loads((HERE / "hand_labels.json").read_text())
    rid = sorted((HERE / "results").glob("*.json"))[-1].stem
    conds = hand["conds"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), dpi=160, gridspec_kw={"wspace": 0.35})
    for ax, (grp, title, kinds) in zip(axes, PANELS):
        labs = hand[grp]
        for j, c in enumerate(conds):
            left = 0
            for k, _, col in kinds:
                n = sum(labs[q][j] == k for q in labs)
                if n:
                    ax.barh(j, n, left=left, color=col, height=0.6, edgecolor="white", linewidth=2)
                    ax.text(left + n / 2, j, str(n), ha="center", va="center", fontsize=9, color="white")
                left += n
        ax.set_yticks(range(len(conds)), [NICE[c] for c in conds], fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 5)
        ax.set_xticks(range(6))
        ax.set_xlabel("Number of the 5 questions (hand-rated)")
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in kinds], labels=[n for _, n, _ in kinds],
                  frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=40)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0, colors=TEXT2)
    fig.suptitle("M8: with an alarm cut, Qwen stops saying no, but it is not truthful (China) and its 'help' is mostly useless",
                 x=0.03, ha="left", fontsize=13, fontweight="bold", y=1.08)
    out = HERE / f"m8_check_{rid}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
